#!/usr/bin/env python3
"""Independently audit stored observations, replication, summaries, and provenance."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    directory=args.directory.resolve()
    manifest=json.loads((directory/'manifest.json').read_text())
    summary=json.loads((directory/'analysis'/'summary.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((directory/'raw').glob('*.json'))]
    expected={(j['id'],j['run']) for j in manifest['job_order']}
    observed=[(d['config']['id'],d['config']['run']) for d in records]
    assert len(observed)==len(set(observed)), 'Duplicate process identity'
    assert set(observed)==expected,'Missing or unexpected process records'
    assert digest(ROOT/'src'/'ane_bench.m')==manifest['source_sha256'],'Native source changed'
    assert digest(ROOT/'build'/'ane_bench')==manifest['binary_sha256'],'Native binary changed'
    accepted=defaultdict(list);states=defaultdict(set)
    for d in records:
        c=d['config'];states[c['id']].add(d['status'])
        if d['status']!='ok':continue
        assert d['backend']=='direct_ane' and d['correctness_pass']
        if max(d.get('thermal_start',0),d.get('thermal_end',0))>=2:continue
        for name in ['kernel_samples_ms','end_to_end_samples_ms']:
            values=d[name]
            assert len(values)==c['samples']
            assert all(math.isfinite(x) and x>0 for x in values)
        for v in d['validation']:
            e=v['implementation_error']
            assert e['finite'] and e['relative_l2']<=.03 and e['max_abs']<=.02
        e=d['post_measurement_error']
        assert e['finite'] and e['relative_l2']<=.03 and e['max_abs']<=.02
        accepted[c['id']].append(d)
    assert set(accepted)=={r['id'] for r in summary['configurations']}
    for row in summary['configurations']:
        ds=accepted[row['id']]
        expected_median=statistics.median(statistics.median(d['end_to_end_samples_ms']) for d in ds)
        assert math.isclose(expected_median,row['median_e2e_ms'],rel_tol=1e-12)
        assert row['processes']==len(ds)
        assert row['max_relative_l2_error']==max(d['max_relative_l2_error'] for d in ds)
    assert sum(map(len,accepted.values()))==summary['accepted_processes']
    report=dict(status='passed',recorded_processes=len(records),planned_processes=len(expected),
                accepted_processes=sum(map(len,accepted.values())),accepted_configurations=len(accepted),
                stable_status_configurations=sum(len(v)==1 for v in states.values()),
                failed_processes=sum(d['status']!='ok' for d in records),
                native_source_hash_matches=True,native_binary_hash_matches=True,
                timing_arrays_and_validation_checked=True,summary_medians_reproduced=True)
    (directory/'analysis'/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    paths=[directory/'manifest.json',directory/'execution_summary.json']
    for subdir in ['raw','configs','logs']:
        paths.extend(p for p in (directory/subdir).rglob('*') if p.is_file())
    (directory/'CHECKSUMS.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(directory)}\n' for p in sorted(paths)))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
