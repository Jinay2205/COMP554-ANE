#!/usr/bin/env python3
"""Publication figures generated exclusively from accepted measured records."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build'/'matplotlib-cache'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'build'/'font-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import paired_speedup_ci

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
                     'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
COLORS={'fp16':'#2455a4','w8a16':'#df8c20','w8a8':'#278163'}


def save(fig,directory,name):
    fig.savefig(directory/f'{name}.pdf')
    fig.savefig(directory/f'{name}.png',dpi=220)
    plt.close(fig)


def annotate_tradeoff(ax,mainrows):
    baselines={(r['config']['channels'],r['config']['positions']):r['median_e2e_ms'] for r in mainrows if r['config']['precision']=='fp16' and r['config']['group']==1}
    for row in mainrows:
        cfg=row['config'];base=baselines.get((cfg['channels'],cfg['positions']))
        if base:
            ax.scatter(100*row['max_relative_l2_error'],base/row['median_e2e_ms'],s=24,color=COLORS[cfg['precision']],marker='o' if cfg['group']==1 else 's',alpha=.8)
    ax.axvline(1,color='#888888',ls=':',lw=.8);ax.axvline(5,color='#888888',ls='--',lw=.8);ax.axhline(1,color='#777777',lw=.7)
    ax.set_xlim(left=0,right=max(5.4,ax.get_xlim()[1]));ax.set_xlabel('Worst validation relative L2 error (%)');ax.set_ylabel('Speedup over FP16 / group 1')
    present={r['config']['precision'] for r in mainrows}
    ax.legend(handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=color,label=prec.upper(),markersize=5) for prec,color in COLORS.items() if prec in present],frameon=False)
    ax.grid(alpha=.15)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    directory=args.directory.resolve();summary=json.loads((directory/'analysis'/'summary.json').read_text());rows=summary['configurations']
    if not rows:raise SystemExit('No accepted hardware data: no performance plots will be produced.')
    out=directory/'analysis'/'figures';out.mkdir(exist_ok=True)
    mainrows=[r for r in rows if r['config'].get('experiment')=='main']
    shapes=sorted({(r['config']['channels'],r['config']['positions']) for r in mainrows})
    if shapes:
        fig,axes=plt.subplots(1,2,figsize=(7.0,2.6))
        ax=axes[0];w=.34
        for offset,prec in [(-w/2,'fp16'),(w/2,'w8a16')]:
            for index,(c,s) in enumerate(shapes):
                data=[r for r in mainrows if r['config']['channels']==c and r['config']['positions']==s and r['config']['precision']==prec]
                base=next((r for r in data if r['config']['group']==1),None)
                grouped=max(data,key=lambda r:r['config']['group']) if data else None
                if not base or not grouped or grouped['config']['group']==1:continue
                ci=paired_speedup_ci(base['run_e2e_ms'],grouped['run_e2e_ms'])
                val=ci['ratio'];err=None if ci['low'] is None else [[max(0,val-ci['low'])],[max(0,ci['high']-val)]]
                ax.bar(index+offset,val,width=w,color=COLORS[prec],yerr=err,capsize=2,error_kw={'lw':.7})
        ax.set_xticks(range(len(shapes)),[f'{c}/{s}' for c,s in shapes],rotation=30,ha='right',fontsize=7)
        ax.set_xlabel('Channels / positions');ax.set_ylabel('Grouped / group-1 speedup');ax.axhline(1,color='#777777',lw=.7);ax.grid(axis='y',alpha=.15)
        ax.legend(handles=[Line2D([0],[0],lw=6,color=COLORS[p],label=p.upper()) for p in ['fp16','w8a16'] if any(r['config']['precision']==p for r in mainrows)],frameon=False)
        ax.set_title('(a) Grouping, precision held fixed')
        annotate_tradeoff(axes[1],mainrows);axes[1].set_title('(b) Error and completed-work speedup')
        fig.tight_layout(w_pad=1.8);save(fig,out,'overview')
        fig,ax=plt.subplots(figsize=(3.45,2.45));annotate_tradeoff(ax,mainrows);fig.tight_layout();save(fig,out,'precision_tradeoff')
    cases=[e for e in summary['selector']['evaluations'] if e['status']=='ok' and e['split']=='test' and e['error_budget']==.05 and e.get('baseline_ms')]
    if cases:
        fig,ax=plt.subplots(figsize=(3.45,2.5));x=list(range(len(cases)));w=.23
        series=[('FP16 / group 4',-w,'#b9c7dc','fixed_group4_ms'),('Selected',0,'#2455a4','selected_ms'),('Best eligible',w,'#8eaf91','oracle_ms')]
        for label,offset,color,key in series:
            vals=[e['baseline_ms']/e[key] if e.get(key) else 0 for e in cases]
            ax.bar([i+offset for i in x],vals,width=w,label=label,color=color)
        ax.set_xticks(x,[f"C={e['shape'][1]}, S={e['shape'][2]}" for e in cases]);ax.axhline(1,color='#555555',lw=.7)
        ax.set_ylabel('Speedup over FP16 / group 1');ax.legend(frameon=False,fontsize=6.5);ax.grid(axis='y',alpha=.2)
        ax.set_title('Held-out selection, 5% error budget');fig.tight_layout();save(fig,out,'selector')
    raw=[]
    for p in sorted((directory/'raw').glob('*.json')):
        d=json.loads(p.read_text())
        if d.get('backend')=='direct_ane' and d.get('config',{}).get('experiment')=='main':raw.append(d)
    if raw:
        groups=sorted({d['config']['group'] for d in raw});precisions=[p for p in ['fp16','w8a16','w8a8'] if any(d['config']['precision']==p for d in raw)]
        fig,ax=plt.subplots(figsize=(3.45,2.3));palette={'ok':'#c7dfd4','validation':'#f5dda3','compile_load':'#edc2bd','mixed':'#d5d9df'}
        for y,prec in enumerate(precisions):
            for x,g in enumerate(groups):
                subset=[d for d in raw if d['config']['precision']==prec and d['config']['group']==g]
                if not subset:continue
                outcomes=Counter('ok' if d['status']=='ok' else d.get('stage','mixed') for d in subset)
                state=next(iter(outcomes)) if len(outcomes)==1 else 'mixed'
                ids={d['config']['id'] for d in subset};good={d['config']['id'] for d in subset if d['status']=='ok'}
                ax.add_patch(plt.Rectangle((x-.48,y-.45),.96,.90,color=palette.get(state,palette['mixed'])))
                word={'ok':'accepted','validation':'numerical reject','compile_load':'compile reject','mixed':'mixed'}[state if state in palette else 'mixed']
                label=f'{len(good)}/{len(ids)} accepted' if state=='ok' else f'{len(good)}/{len(ids)} accepted\n{word}'
                ax.text(x,y,label,ha='center',va='center',fontsize=7)
        ax.set_xlim(-.5,len(groups)-.5);ax.set_ylim(len(precisions)-.5,-.5)
        ax.set_xticks(range(len(groups)),[f'Group {g}' for g in groups]);ax.set_yticks(range(len(precisions)),[p.upper() for p in precisions]);ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title('Main-study configuration eligibility');fig.tight_layout();save(fig,out,'capability')
    mapping=[r for r in rows if r['config'].get('experiment')=='mapping']
    if mapping:
        fig,ax=plt.subplots(figsize=(3.45,2.3));shapes=sorted({(r['config']['channels'],r['config']['positions'],r['config']['group']) for r in mapping})
        w=.34
        for offset,op,color in [(-w/2,'conv','#2455a4'),(w/2,'matmul','#df8c20')]:
            values=[]
            for c,s,g in shapes:
                r=next((r for r in mapping if (r['config']['channels'],r['config']['positions'],r['config']['group'],r['config']['operator'])==(c,s,g,op)),None)
                values.append(r['median_e2e_ms'] if r else 0)
            ax.bar([i+offset for i in range(len(shapes))],values,width=w,label=op,color=color)
        ax.set_xticks(range(len(shapes)),[f'C={c}, S={s}\ngroup={g}' for c,s,g in shapes],fontsize=7)
        ax.set_ylabel('End-to-end latency (ms)');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
        fig.tight_layout();save(fig,out,'mapping')
    print(f'Publication figures written to {out}')


if __name__=='__main__':main()
