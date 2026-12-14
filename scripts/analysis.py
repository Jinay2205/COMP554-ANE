#!/usr/bin/env python3
"""Analyze recorded, correctness-checked ANE measurements without inventing data."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import random
import statistics
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    x = (len(ordered)-1)*p
    lo = int(math.floor(x)); hi = int(math.ceil(x))
    return ordered[lo]*(hi-x)+ordered[hi]*(x-lo) if hi != lo else ordered[lo]


def median(values):
    return statistics.median(values) if values else None


def paired_speedup_ci(base, candidate, draws=2000):
    """Bootstrap independent-process pairs, never individual within-process samples."""
    runs = sorted(set(base) & set(candidate))
    ratios = [base[r]/candidate[r] for r in runs if base[r] > 0 and candidate[r] > 0]
    if not ratios:
        return dict(ratio=None, low=None, high=None, processes=0)
    ratio = median(ratios)
    if len(ratios) < 2:
        return dict(ratio=ratio, low=None, high=None, processes=len(ratios))
    rng = random.Random(554)
    boots = [median([ratios[rng.randrange(len(ratios))] for _ in ratios]) for _ in range(draws)]
    return dict(ratio=ratio, low=percentile(boots, .025), high=percentile(boots, .975), processes=len(ratios))


def shape_key(config):
    return (config['workload'], config['channels'], config['positions'], config['depth'],
            config.get('hidden', 2*config['channels']), bool(config['reuse']), config['operator'])


def features(row, ratio):
    cfg = row['config']
    dispatches = cfg['depth']/cfg['group']
    # An explicit logical movement proxy, not a memory-controller measurement.
    # Includes encoded weights and two host-visible intermediate boundaries.
    movement = (row['weight_storage_bytes'] + 2*row['activation_buffer_bytes']*dispatches)/2**20
    work = row['useful_operations']/1e9
    roof = movement if ratio is None else max(work, ratio*movement)
    return [dispatches, roof, 1.0]


def nnls_fit(xs, ys, iterations=600):
    """Small nonnegative least-squares solver using coordinate descent.

    Rows are divided by observed latency: minimizes squared relative error.
    Features are scaled to unit RMS before coordinate descent.
    """
    if not xs or len(xs) != len(ys) or any(y <= 0 for y in ys):
        raise ValueError('positive observations are required')
    n, m = len(xs), len(xs[0])
    a = [[x/y for x in row] for row, y in zip(xs, ys)]
    scales = [math.sqrt(sum(row[j]**2 for row in a)/n) or 1.0 for j in range(m)]
    a = [[row[j]/scales[j] for j in range(m)] for row in a]
    beta, pred = [0.0]*m, [0.0]*n
    for _ in range(iterations):
        maxchange = 0
        for j in range(m):
            den = sum(row[j]**2 for row in a)
            if den == 0:
                continue
            num = sum(a[i][j]*(1-pred[i]+a[i][j]*beta[j]) for i in range(n))
            new = max(0.0, num/den)
            delta = new-beta[j]; beta[j] = new
            if delta:
                for i in range(n):
                    pred[i] += a[i][j]*delta
            maxchange = max(maxchange, abs(delta))
        if maxchange < 1e-10:
            break
    return [b/scale for b, scale in zip(beta, scales)]


def fit_model(rows):
    if len(rows) < 3:
        return None
    shapes = sorted({shape_key(row['config']) for row in rows})
    if len(shapes) < 2:
        return None
    candidates = [0, .001, .003, .01, .03, .1, .3, 1, 3, 10, 30, 100, None]
    scored = []
    for ratio in candidates:
        errors = []
        if len(shapes) >= 2:
            for held in shapes:
                train = [r for r in rows if shape_key(r['config']) != held]
                test = [r for r in rows if shape_key(r['config']) == held]
                if len(train) < 3:
                    continue
                beta = nnls_fit([features(r, ratio) for r in train], [r['median_e2e_ms'] for r in train])
                errors += [abs(sum(b*x for b, x in zip(beta, features(r, ratio)))/r['median_e2e_ms']-1) for r in test]
        if not errors:
            beta = nnls_fit([features(r, ratio) for r in rows], [r['median_e2e_ms'] for r in rows])
            errors = [abs(sum(b*x for b, x in zip(beta, features(r, ratio)))/r['median_e2e_ms']-1) for r in rows]
        scored.append((statistics.mean(errors), candidates.index(ratio), ratio))
    cv_error, _, chosen = min(scored)
    beta = nnls_fit([features(r, chosen) for r in rows], [r['median_e2e_ms'] for r in rows])
    return dict(coefficients=beta, roof_ratio=chosen, training_configs=len(rows), training_shapes=len(shapes),
                training_shape_cv_mean_absolute_relative_error=cv_error,
                formula='a*dispatches + b*max(useful_GFLOP, ratio*logical_MiB) + c; ratio=null uses memory only')


def predict(row, model):
    return max(1e-9, sum(b*x for b, x in zip(model['coefficients'], features(row, model['roof_ratio']))))


def collect(directory):
    rawpaths = sorted((directory/'raw').glob('*.json'))
    records = []
    failures = []
    groups = defaultdict(list)
    exclusions = []
    seen = set()
    for path in rawpaths:
        record = json.loads(path.read_text())
        cfg = record.get('config', {})
        identity = (cfg.get('id'), cfg.get('run'))
        if identity in seen:
            raise ValueError(f'Duplicate process/configuration identity: {identity}')
        seen.add(identity)
        records.append(record)
        if record.get('backend') != 'direct_ane' or record.get('status') != 'ok' or not record.get('correctness_pass'):
            failures.append(dict(file=path.name, backend=record.get('backend'), status=record.get('status'),
                                 stage=record.get('stage'), error=record.get('error'), config=cfg))
            continue
        if max(record.get('thermal_start', 0), record.get('thermal_end', 0)) >= 2:
            exclusions.append(dict(file=path.name, reason='serious_or_critical_thermal_state', config=cfg))
            continue
        for key in ['kernel_samples_ms', 'end_to_end_samples_ms']:
            values = record[key]
            if not values or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in values):
                raise ValueError(f'Invalid measurements in {path}: {key}')
        groups[cfg['id']].append(record)
    rows = []
    for cid, items in groups.items():
        first = items[0]
        cfg = {k:v for k,v in first['config'].items() if k != 'run'}
        # Ensure a group does not silently combine different logical experiments.
        for record in items:
            assert {k:v for k,v in record['config'].items() if k != 'run'} == cfg
        thermal = [x.get('thermal_end') for x in items]
        row = dict(id=cid, config=cfg, processes=len(items),
                   median_kernel_ms=median([median(x['kernel_samples_ms']) for x in items]),
                   median_e2e_ms=median([median(x['end_to_end_samples_ms']) for x in items]),
                   p95_e2e_ms=percentile(list(itertools.chain.from_iterable(x['end_to_end_samples_ms'] for x in items)), .95),
                   max_relative_l2_error=max(x['max_relative_l2_error'] for x in items),
                   max_implementation_error=max(v['implementation_error']['relative_l2'] for x in items for v in x['validation']),
                   compile_ms=median([x['compile_ms'] for x in items]), load_ms=median([x['load_ms'] for x in items]),
                   weight_preparation_ms=median([x['weight_preparation_ms'] for x in items]),
                   useful_operations=first['useful_operations'], weight_storage_bytes=first['weight_storage_bytes'],
                   activation_buffer_bytes=first['activation_buffer_bytes'], platform=first['platform'],
                   run_e2e_ms={x['config']['run']:median(x['end_to_end_samples_ms']) for x in items},
                   thermal_end_states=thermal)
        row['useful_tops'] = row['useful_operations']/(row['median_kernel_ms']*1e9)
        rows.append(row)
    return records, failures, exclusions, sorted(rows, key=lambda r:r['id'])


def evaluate_selector(rows):
    train = [r for r in rows if r['config'].get('experiment')=='main' and r['config'].get('split')=='train']
    models = {}
    for precision in ['fp16', 'w8a16', 'w8a8']:
        model = fit_model([r for r in train if r['config']['precision']==precision])
        if model:
            models[precision] = model
    evaluations = []
    for split in ['test', 'transfer']:
        test = [r for r in rows if r['config'].get('split')==split]
        for shape in sorted({shape_key(r['config']) for r in test}):
            cases = [r for r in test if shape_key(r['config'])==shape]
            for budget in [.01, .05]:
                eligible = [r for r in cases if r['max_relative_l2_error'] <= budget]
                learned = [r for r in eligible if r['config']['precision'] in models]
                record = dict(split=split, shape=list(shape), error_budget=budget,
                              eligible_candidates=len(eligible), predictable_candidates=len(learned))
                if not eligible or not learned:
                    record['status']='no_eligible_candidate' if not eligible else 'no_fitted_model'
                    evaluations.append(record)
                    continue
                chosen = min(learned, key=lambda r: predict(r,models[r['config']['precision']]))
                oracle = min(eligible, key=lambda r:r['median_e2e_ms'])
                base = next((r for r in cases if r['config']['precision']=='fp16' and r['config']['group']==1),None)
                record.update(status='ok', selected_id=chosen['id'], oracle_id=oracle['id'],
                              selected_precision=chosen['config']['precision'], selected_group=chosen['config']['group'],
                              selected_ms=chosen['median_e2e_ms'], oracle_ms=oracle['median_e2e_ms'],
                              regret=chosen['median_e2e_ms']/oracle['median_e2e_ms']-1,
                              prediction_ms=predict(chosen,models[chosen['config']['precision']]),
                              selected_error=chosen['max_relative_l2_error'])
                if base:
                    record['baseline_ms']=base['median_e2e_ms']
                    record['speedup_ci']=paired_speedup_ci(base['run_e2e_ms'],chosen['run_e2e_ms'])
                heuristic = next((r for r in eligible if r['config']['precision']=='fp16' and r['config']['group']==4),None)
                if heuristic:
                    record['fixed_group4_id']=heuristic['id']
                    record['fixed_group4_ms']=heuristic['median_e2e_ms']
                    record['speedup_over_group4_ci']=paired_speedup_ci(heuristic['run_e2e_ms'],chosen['run_e2e_ms'])
                evaluations.append(record)
    prediction_errors = []
    for r in rows:
        if r['config'].get('split')=='test' and r['config']['precision'] in models:
            pred = predict(r,models[r['config']['precision']])
            prediction_errors.append(abs(pred/r['median_e2e_ms']-1))
    return dict(models=models, evaluations=evaluations,
                heldout_prediction_median_absolute_relative_error=median(prediction_errors),
                heldout_prediction_mean_absolute_relative_error=statistics.mean(prediction_errors) if prediction_errors else None)


def latex_escape(value):
    return str(value).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')


def write_latex(summary, rows, destination):
    d = summary
    text = [r'% Automatically generated from recorded native results. Do not edit numerical values here.']
    def macro(name,value):
        text.append('\\newcommand{\\'+name+'}{'+str(value)+'}')
    macro('AttemptCount',d['recorded_attempts']); macro('ValidProcessCount',d['accepted_processes'])
    macro('ValidConfigCount',len(rows)); macro('FailedProcessCount',len(d['failures'])); macro('ExcludedProcessCount',len(d['exclusions']))
    macro('MissingProcessCount',d['missing_attempts'])
    chips = sorted({r['platform']['chip'] for r in rows})
    macro('MeasuredChip',latex_escape(', '.join(chips) if chips else 'No accepted hardware measurements'))
    configs = [r for r in rows if r['config'].get('experiment')=='main']
    counts=Counter(r['config']['precision'] for r in configs)
    table=[r'\begin{table}[t]',r'\caption{Accepted main-study configurations and numerical error.}',r'\label{tab:precision}',r'\centering\footnotesize',r'\begin{tabular}{lrrr}',r'\hline',r'Representation & Configs. & Median error & Max. error \\',r'\hline']
    for precision in ['fp16','w8a16','w8a8']:
        errors=[r['max_relative_l2_error'] for r in configs if r['config']['precision']==precision]
        if errors:
            table.append(f'{precision.upper()} & {counts[precision]} & {100*median(errors):.2f}\\% & {100*max(errors):.2f}\\% \\\\')
        else:
            table.append(f'{precision.upper()} & 0 & --- & --- \\\\')
    table += [r'\hline',r'\end{tabular}',r'\end{table}']
    text += table
    table=[r'\begin{table}[t]',r'\caption{Correctness-filtered selector evaluation on held-out shapes.}',r'\label{tab:selector}',r'\centering\footnotesize',r'\begin{tabular}{lrrrr}',r'\hline',r'Split / budget & Cases & Regret & Within 10\% & Speedup \\',r'\hline']
    for split in ['test','transfer']:
        for budget in [.01,.05]:
            cases=[e for e in d['selector']['evaluations'] if e['split']==split and e['error_budget']==budget and e['status']=='ok']
            if not cases:
                attempts=[e for e in d['selector']['evaluations'] if e['split']==split and e['error_budget']==budget]
                if attempts:
                    table.append(f'{split} / {int(100*budget)}\\% & 0 & --- & --- & --- \\\\')
                continue
            reg=median([e['regret'] for e in cases]); near=sum(e['regret']<=.1 for e in cases)/len(cases)
            speed=[e['speedup_ci']['ratio'] for e in cases if e.get('speedup_ci',{}).get('ratio') is not None]
            speed_text=f'{median(speed):.2f}$\\times$' if speed else '---'
            table.append(f'{split} / {int(100*budget)}\\% & {len(cases)} & {100*reg:.1f}\\% & {100*near:.0f}\\% & {speed_text} \\\\')
    table += [r'\hline',r'\end{tabular}',r'\end{table}']
    text += table
    destination.write_text('\n'.join(text)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    directory=args.directory.resolve()
    manifest=json.loads((directory/'manifest.json').read_text())
    records, failures, exclusions, rows=collect(directory)
    platforms={json.dumps(r['platform'],sort_keys=True) for r in rows}
    hardware={(r['platform']['chip'],r['platform']['memory_bytes'],r['platform']['os']) for r in rows}
    if len(hardware)>1:
        raise SystemExit('Refusing to combine different hardware/OS platforms in one analysis.')
    summary=dict(schema_version=1, profile=manifest['profile'], backend=manifest['backend'],
                 recorded_attempts=len(records), planned_attempts=manifest['planned_attempts'],
                 missing_attempts=max(0,manifest['planned_attempts']-len(records)),
                 accepted_processes=sum(r['processes'] for r in rows), failures=failures, exclusions=exclusions,
                 configurations=rows, selector=evaluate_selector(rows),
                 statistical_unit='fresh native process; inner timing observations are not independent replicates',
                 source_sha256=manifest['source_sha256'], binary_sha256=manifest['binary_sha256'])
    analysis_dir=directory/'analysis'; analysis_dir.mkdir(exist_ok=True)
    (analysis_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    fields=['id','experiment','split','workload','channels','positions','depth','group','precision','operator','reuse',
            'processes','median_kernel_ms','median_e2e_ms','p95_e2e_ms','compile_ms','load_ms',
            'max_relative_l2_error','max_implementation_error','useful_tops']
    with (analysis_dir/'configurations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            combined=dict(r['config'],**{k:v for k,v in r.items() if k!='config'})
            writer.writerow({k:combined.get(k) for k in fields})
    write_latex(summary,rows,analysis_dir/'results_generated.tex')
    valid=[e for e in summary['selector']['evaluations'] if e['status']=='ok']
    report=[f"# Recorded experiment analysis ({manifest['profile']})",'',
            f"Accepted processes: {summary['accepted_processes']}; valid configurations: {len(rows)}; failures: {len(failures)}; thermal exclusions: {len(exclusions)}; missing attempts: {summary['missing_attempts']}.",'',
            'All reported performance values require successful direct ANE execution and numerical validation. CPU-reference-only records never enter ANE results.', '',
            '## Selector evaluation','',
            '| Split | Shape (C, S) | Budget | Choice | Speedup | Regret |','|---|---|---:|---|---:|---:|']
    for e in valid:
        speed=e.get('speedup_ci',{}).get('ratio')
        report.append(f"| {e['split']} | {e['shape'][1]}, {e['shape'][2]} | {100*e['error_budget']:.0f}% | {e['selected_precision']} g={e['selected_group']} | {speed:.3f}x | {100*e['regret']:.2f}% |" if speed is not None else f"| {e['split']} | {e['shape'][1]}, {e['shape'][2]} | {100*e['error_budget']:.0f}% | {e['selected_precision']} g={e['selected_group']} | unavailable | {100*e['regret']:.2f}% |")
    if not rows:
        report += ['', '**No accepted ANE performance measurements are available. This file does not establish a completed empirical study.**']
    (analysis_dir/'findings.md').write_text('\n'.join(report)+'\n')
    print(f'Analysis written to {analysis_dir}; accepted {len(rows)} configurations.')
    if not rows:
        raise SystemExit(2)


if __name__=='__main__':
    main()
