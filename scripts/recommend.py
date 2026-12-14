#!/usr/bin/env python3
"""Recommend a validated configuration using fitted training-only latency models."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from analysis import predict
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('--channels',type=int,required=True)
    p.add_argument('--positions',type=int,required=True)
    p.add_argument('--depth',type=int,default=16)
    p.add_argument('--workload',choices=['chain','ffn'],default='chain')
    p.add_argument('--budget',type=float,default=.05,help='maximum relative L2 error, e.g. .05 for 5%%')
    p.add_argument('--execute',type=Path,help='execute the chosen graph and save a new native result here')
    args=p.parse_args()
    summary=json.loads(args.summary.read_text())
    models=summary['selector']['models']
    cases=[r for r in summary['configurations'] if r['config']['channels']==args.channels
           and r['config']['positions']==args.positions and r['config']['depth']==args.depth
           and r['config']['workload']==args.workload and r['config']['operator']=='conv'
           and not r['config']['reuse']]
    eligible=[r for r in cases if r['max_relative_l2_error']<=args.budget and r['config']['precision'] in models]
    if not eligible:
        print(json.dumps(dict(status='no_eligible_validated_configuration',channels=args.channels,
                              positions=args.positions,error_budget=args.budget,
                              explanation='A new shape requires correctness validation; unseen-shape accuracy is not inferred from dimensions.'),indent=2))
        raise SystemExit(2)
    chosen=min(eligible,key=lambda r:predict(r,models[r['config']['precision']]))
    result=dict(status='ok',config=chosen['config'],predicted_e2e_ms=predict(chosen,models[chosen['config']['precision']]),
                cached_validation_error=chosen['max_relative_l2_error'],error_budget=args.budget,
                selection_uses='training-only fitted model plus cached numerical validation; no candidate timing lookup')
    print(json.dumps(result,indent=2))
    if args.execute:
        args.execute.parent.mkdir(parents=True,exist_ok=True)
        config_path=args.execute.with_suffix('.config.json')
        config_path.write_text(json.dumps(dict(chosen['config'],run=0),indent=2)+'\n')
        subprocess.run([str(ROOT/'build'/'ane_bench'),str(config_path.resolve()),str(args.execute.resolve())],cwd=ROOT,check=True)


if __name__=='__main__':main()
