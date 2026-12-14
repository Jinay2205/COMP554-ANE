#!/usr/bin/env python3
"""Short real-hardware diagnostics; these records are not the final dataset."""
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
base=json.loads((ROOT/'configs'/'smoke.json').read_text())
cases=[
    ('conv_fp16_grouped',{}),
    ('conv_fp16_separate',{'group':1}),
    ('conv_fp16_padded',{'positions':16}),
    ('conv_w8a16',{'precision':'w8a16'}),
    ('conv_w8a8',{'precision':'w8a8'}),
    ('matmul_fp16',{'operator':'matmul'}),
    ('expansion_grouped',{'workload':'ffn','hidden':256}),
    ('expansion_separate',{'workload':'ffn','hidden':256,'group':1}),
]
out=ROOT/'results'/'hardware_diagnostics'
out.mkdir(parents=True,exist_ok=True)
failures=0
for name,changes in cases:
    config=dict(base,**changes)
    config.update(id=name,warmups=1,samples=3,artifact_dir=str(out/name/'artifacts'))
    folder=out/name;folder.mkdir(exist_ok=True)
    config_path=folder/'config.json';result_path=folder/'result.json'
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    try:
        with (folder/'native.log').open('w') as logfile:
            process=subprocess.run([str(ROOT/'build'/'ane_bench'),str(config_path),str(result_path)],cwd=ROOT,stdout=logfile,stderr=subprocess.STDOUT,timeout=120)
        result=json.loads(result_path.read_text()) if result_path.exists() else {'status':'failed','error':f'Process exit {process.returncode} without a JSON result'}
    except (subprocess.TimeoutExpired,ValueError) as error:
        result={'status':'failed','error':str(error)}
    if name=='conv_fp16_grouped' and result_path.exists():
        (ROOT/'results'/'smoke_local.json').write_bytes(result_path.read_bytes())
    ok=result.get('status')=='ok'
    failures+=not ok
    maxerr=max((v['implementation_error'].get('relative_l2',0) or 0 for v in result.get('validation',[])),default=None)
    if ok:
        print(f'PASS {name}: semantic relative L2 error <= {maxerr:.6g}',flush=True)
    else:
        print(f'FAIL {name}: {result.get("stage", "process")}: {result.get("error", "unknown failure")}',flush=True)
print(f'Diagnostic summary: {len(cases)-failures}/{len(cases)} passed. Files saved in {out}',flush=True)
sys.exit(1 if failures else 0)
