#!/usr/bin/env python3
"""Run real native workloads; retain every failure and every raw observation."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration_id(config):
    fields = {k: v for k, v in config.items() if k not in {'run', 'id', 'artifact_dir'}}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def design(profile):
    if profile == 'pilot':
        shapes = [(128, 32, 'train'), (256, 64, 'train'), (192, 32, 'test'), (384, 64, 'test')]
        depth, groups, warmups, samples, runs = 4, [1, 4], 3, 25, 1
    else:
        shapes = [(128, 16, 'train'), (256, 64, 'train'), (512, 16, 'train'), (1024, 64, 'train'),
                  (192, 32, 'test'), (768, 128, 'test')]
        depth, groups, warmups, samples, runs = 16, [1, 4, 16], 20, 200, 5
    configs = []
    for (channels, positions, split), precision, group in itertools.product(shapes, ['fp16', 'w8a16', 'w8a8'], groups):
        configs.append(dict(experiment='main', workload='chain', channels=channels, positions=positions,
                            depth=depth, group=group, precision=precision, operator='conv', reuse=False,
                            seed=554, split=split, warmups=warmups, samples=samples))
    if profile == 'full':
        for channels, precision, reuse in itertools.product([1024, 2048], ['fp16', 'w8a16'], [False, True]):
            configs.append(dict(experiment='memory', workload='chain', channels=channels, positions=64,
                                depth=16, group=16, precision=precision, operator='conv', reuse=reuse,
                                seed=554, split='ablation', warmups=warmups, samples=samples))
        for (channels, positions), op, group in itertools.product([(256, 64), (768, 128)], ['conv', 'matmul'], [1, 16]):
            configs.append(dict(experiment='mapping', workload='chain', channels=channels, positions=positions,
                                depth=16, group=group, precision='fp16', operator=op, reuse=False,
                                seed=554, split='ablation', warmups=warmups, samples=samples))
        for (channels, positions), precision, group in itertools.product([(256, 64), (512, 128)], ['fp16', 'w8a16', 'w8a8'], [1, 2, 4]):
            configs.append(dict(experiment='transfer', workload='ffn', channels=channels, hidden=channels*2,
                                positions=positions, depth=4, group=group, precision=precision, operator='conv',
                                reuse=False, seed=554, split='transfer', warmups=warmups, samples=samples))
    for config in configs:
        config['id'] = configuration_id(config)
    return configs, runs


def completed_record(path, config, backend):
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
    except (ValueError, OSError):
        return False
    # Resume completed attempts, including explicit failures; use a fresh output
    # directory for a changed runtime or retry-failures to rerun failed attempts.
    return record.get('config') == config and record.get('backend') == backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['pilot', 'full'], default='full')
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'full')
    parser.add_argument('--runs', type=int)
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--retry-failures', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configs, default_runs = design(args.profile)
    runs = args.runs if args.runs is not None else default_runs
    if runs < 1:
        parser.error('--runs must be positive')
    jobs = []
    order_rng = random.Random(554)
    for run in range(runs):
        block = [dict(config, run=run) for config in configs]
        order_rng.shuffle(block)
        jobs.extend(block)
    binary = ROOT/'build'/'ane_bench'
    if not binary.exists():
        raise SystemExit('Build first: sh scripts/build.sh')
    metadata = dict(schema_version=1, profile=args.profile, created_utc=datetime.now(timezone.utc).isoformat(),
                    backend='cpu_reference' if args.reference_only else 'direct_ane',
                    binary_sha256=sha256(binary), source_sha256=sha256(ROOT/'src'/'ane_bench.m'),
                    analysis_sha256=sha256(ROOT/'scripts'/'analysis.py') if (ROOT/'scripts'/'analysis.py').exists() else None,
                    profile_note='pilot is exploratory: one process per configuration unless runs is overridden' if args.profile=='pilot' else 'five fresh processes per configuration unless runs is overridden',
                    runs=runs, configurations=configs, job_order=jobs, planned_attempts=len(jobs),
                    completion_timing='synchronous evaluation plus IOSurface output lock for each submitted graph',
                    validation_patterns=['bounded_random','zeros','signed_ramp','large_signed'])
    manifest = out/'manifest.json'
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        for key in ['backend', 'binary_sha256', 'source_sha256', 'configurations', 'runs']:
            if prior.get(key) != metadata.get(key):
                raise SystemExit(f'Refusing to mix incompatible results ({key} changed). Use a new --out directory.')
    else:
        manifest.write_text(json.dumps(metadata, indent=2)+'\n')
    if args.dry_run:
        print(json.dumps(dict(configurations=len(configs), runs=runs, planned_attempts=len(jobs), output=str(out)),indent=2))
        return
    raw = out/'raw'; inputs = out/'configs'; logs = out/'logs'
    for directory in [raw, inputs, logs]:
        directory.mkdir(exist_ok=True)
    failures, successes, skipped = 0, 0, 0
    start = time.monotonic()
    for index, config in enumerate(jobs, 1):
        job_name = f"{config['id']}_r{config['run']:02d}"
        config_path, result_path = inputs/f'{job_name}.json', raw/f'{job_name}.json'
        config_path.write_text(json.dumps(config, indent=2)+'\n')
        backend = metadata['backend']
        if completed_record(result_path, config, backend):
            old = json.loads(result_path.read_text())
            if not (args.retry_failures and old.get('status')=='failed'):
                skipped += 1
                continue
        cmd = [str(binary), str(config_path), str(result_path)]
        if args.reference_only:
            cmd.append('--reference-only')
        with (logs/f'{job_name}.log').open('w') as logfile:
            try:
                process = subprocess.run(cmd, cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT, timeout=args.timeout)
                if not result_path.exists():
                    raise RuntimeError(f'native process exited {process.returncode} without a result')
                record = json.loads(result_path.read_text())
                # A crash/nonzero exit invalidates even a previously written success.
                if process.returncode and record.get('status')!='failed':
                    record.update(status='failed', stage='process_exit', error=f'exit {process.returncode}')
                    result_path.write_text(json.dumps(record, indent=2)+'\n')
            except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
                record = dict(schema_version=1, status='failed', stage='orchestrator', error=str(error),
                              backend=backend, config=config, timestamp_utc=datetime.now(timezone.utc).isoformat())
                result_path.write_text(json.dumps(record, indent=2)+'\n')
        ok = record.get('status') in {'ok', 'reference_only'}
        successes += int(ok); failures += int(not ok)
        latency = record.get('median_end_to_end_ms')
        display = f'{latency:.4f} ms' if latency is not None else record.get('error', record.get('status'))
        print(f'[{index}/{len(jobs)}] {config["experiment"]} C={config["channels"]} S={config["positions"]} '
              f'{config["precision"]} g={config["group"]} run={config["run"]}: {display}', flush=True)
        # Do not launch hundreds of attempts after a known environment-wide failure.
        if index == 1 and record.get('stage') in {'iosurface', 'runtime'}:
            raise SystemExit('Hardware access failed. Inspect the saved JSON/log and run from normal macOS Terminal.')
    summary = dict(successes_this_invocation=successes, failures_this_invocation=failures, skipped=skipped,
                   elapsed_seconds=time.monotonic()-start, completed_utc=datetime.now(timezone.utc).isoformat())
    (out/'execution_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
