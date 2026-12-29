"""Build aggregate statistics from 56 local end-point evaluations."""
import json
from pathlib import Path
from scripts.p0base_stats import *

def main():
    root=Path('work/runs')
    runs=[];scores={};weights={};docs={};audits=[]
    for n,(arm,method,heads,k,v,w,params,size) in SPECS.items():
        for seed in GROUPS['all']:
            t=f'{n}_{seed}'
            train=json.loads((root/(t+'.json')).read_text())
            ev=json.loads((root/'evaluation'/(t+'.json')).read_text())
            assert train['meta']['run']==ev['tag']==t
            assert train['meta']['parameters']==params and train['targets']==100000000
            assert ev['bytes_2048']['torch.bfloat16']==size
            marks={r['tokens']:r for r in train['history']}
            row=dict(arm=arm,seed=seed,heads=heads,k=k,v=v,window=w,parameters=params,
                     bf16_bytes=size,val20=marks[20000000]['full_val'],val50=marks[50000000]['full_val'])
            for f,(nd,nt) in SETS.items():
                q=ev[f]
                assert q['ids']==docs.setdefault(f,q['ids']) and len(q['ids'])==nd
                assert q['targets']==weights.setdefault(f,q['targets']) and sum(q['targets'])==nt
                scores[arm,seed,f]=np.asarray(q['loss_sums'])
                assert abs(math.fsum(q['loss_sums'])/nt-q['nll'])<1e-10
                row[f]=q['nll']
            runs.append(row)
            for r in ev['audit']:
                assert r['causal_max_abs']==0
                for metric in ['same','compact_full','materialized_full']:
                    audits.append(dict(arm=arm,dtype=r['dtype'],check=metric,**r[metric]))
    dest=Path('work/summary')
    dest.mkdir(exist_ok=True)
    save_summary(dest,summarize(runs,scores,weights,audits))

if __name__=='__main__':main()
