#!/usr/bin/env python3
"""Optional independent comparison of the fitted solver with SciPy NNLS."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from analysis import features


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    directory=args.directory.resolve();s=json.loads((directory/'analysis'/'summary.json').read_text());checks={}
    for precision,model in s['selector']['models'].items():
        rows=[r for r in s['configurations'] if r['config']['experiment']=='main'
              and r['config']['split']=='train' and r['config']['precision']==precision]
        x=np.array([features(r,model['roof_ratio']) for r in rows]);y=np.array([r['median_e2e_ms'] for r in rows])
        exact,_=nnls(x/y[:,None],np.ones(len(y)))
        gap=float(np.max(np.abs(x@exact-x@np.array(model['coefficients']))/y))
        if gap>=1e-5:raise SystemExit(f'{precision}: solver prediction discrepancy {gap} exceeds verification threshold')
        checks[precision]={'max_relative_prediction_difference_vs_scipy_nnls':gap}
    result=dict(status='passed',models=checks)
    (directory/'analysis'/'solver_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
