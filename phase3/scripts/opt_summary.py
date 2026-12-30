"""Recompute aggregate tables on CPU. No accelerator, model or data required."""
from pathlib import Path
import csv,json,sys,math
from statistics import median
from collections import defaultdict

def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:(format(v,'.10g') if isinstance(v,float) else v) for k,v in row.items()})

def read(p):return json.loads(p.read_text())
arms=('treek12v4','gqa2')
names=('original','prealloc','fused','graph','parallel','hybrid')
dims=[(1,2048),(1,128),(1,512),(4,512),(4,2048),(1,8000),(4,4096)]
def collect(d):
    checks=[]
    profiles=[]
    for a in arms:
        cases=read(d/f'final_{a}.json')
        assert len(cases)==51 and len(set((z['batch'],z['length'],z['variant']) for z in cases))==51
        for name in names[1:]:
            sub=[z for z in cases if z['variant']==name]
            checks.append(dict(arm=a,variant=name,cases=len(sub),positions=sum(z['batch']*(1+z['steps']) for z in sub),
                               mismatches=sum(z['bad_positions'] for z in sub),changed=sum(z['changed'] for z in sub),
                               max_abs=max(z['max_abs'] for z in sub),max_rel=max(z['rel_l2'] for z in sub)))
        for name in names:
            p=read(d/f'profile_{a}_{name}.json')
            assert p['arm']==a and p['variant']==name
            for phase in ('prefill','decode'):
                u=p[phase]
                record=dict(arm=a,variant=name,phase=phase,events=u['count'],wall_us=u['wall_us'],activity_us=u['activity_us'])
                for k in ('attention','projection','norm','copy_cat_store','pointwise','others'):
                    record[k+'_us']=u['groups'].get(k,(0,0))[1]
                profiles.append(record)
    assert max(t['max_abs'] for t in checks)==0 and sum(t['changed'] for t in checks)==0
    vals=read(d/'validation.json')
    assert len(vals)==32 and len({(r['seed'],r['arm'],r['doc']) for r in vals})==32
    validation=[]
    for arm in arms:
        sample=[r for r in vals if r['arm']==arm]
        assert {r['seed'] for r in sample}==set(range(6202,6210))
        validation.append(dict(arm=arm,variant='hybrid',seeds=8,prompts=len(sample),
                        positions=sum(r['positions'] for r in sample),max_abs=max(r['max_abs'] for r in sample),
                        greedy_steps=sum(r['greedy_steps'] for r in sample),changed=sum(r['changed'] for r in sample)))
    assert all(q['max_abs']==0 and not q['changed'] for q in validation)
    save(d/'validation.csv',validation)
    save(d/'checks.csv',checks)
    save(d/'profiling.csv',profiles)
    data=defaultdict(list)
    guard={}
    for f in sorted((d/'times').glob('*.json')):
        obj=read(f)
        a,b,n,v,s=[obj[k] for k in ['arm','batch','n','variant','seed']]
        trials=obj['trials']
        assert len(trials)==9 and obj['steps']==32
        for t in trials:
            assert all(math.isfinite(x) for x in t.values())
            assert t['peak']>=max(t['replay_peak'],obj['init_peak'],obj['base']+obj['end_capacity'])
            assert t['reserved']>=t['peak']
            assert t['decode_ms']>0 and t['prefill_ms']>0
            assert guard.setdefault((a,b,n,s),(t['first'],t['last']))==(t['first'],t['last'])
        data[a,b,n,v].append(obj)
    perf=[]
    for b,n in dims:
        for a in arms:
            for v in (names if (b,n)==(1,2048) else names[3:]):
                group=data[a,b,n,v]
                assert sorted(o['seed'] for o in group)==[6205,6208],(a,b,n,v)
                trials=[t for o in group for t in o['trials']]
                row=dict(batch=b,length=n,arm=a,variant=v,repeats=len(trials))
                for k in ('prefill_ms','decode_ms'):
                    values=sorted(t[k] for t in trials)
                    row[k]=median(values)
                    row[k+'_p10'],row[k+'_p90']=values[1],values[-2]
                row['decode_tok_s']=1000*b/row['decode_ms']
                row['prefill_tok_s']=1000*b*n/row['prefill_ms']
                for k in ('base','capacity','end_capacity','after_setup','init_peak'):
                    row[k+'_mib']=median(o[k] for o in group)/2**20
                for k in ('peak','reserved','replay_peak'):
                    row[k+'_mib']=median(t[k] for t in trials)/2**20
                row['max_peak_mib']=max(t['peak'] for t in trials)/2**20
                row['setup_ms_min']=min(o['setup_ms'] for o in group)
                row['setup_ms_max']=max(o['setup_ms'] for o in group)
                perf.append(row)
    assert len(data)==len(perf)==48
    save(d/'measurements.csv',perf)
    pairs=[]
    for r in perf:
        if r['arm']!=arms[0]:continue
        g=next(q for q in perf if q['arm']==arms[1] and all(q[k]==r[k] for k in ['batch','length','variant']))
        row={k:r[k] for k in ('batch','length','variant')}
        for k in ('prefill_ms','decode_ms','decode_tok_s','end_capacity_mib','peak_mib','reserved_mib'):
            row[k+'_pct']=100*(r[k]/g[k]-1)
        pairs.append(row)
    save(d/'paired.csv',pairs)
    print(len(perf),'configurations',sum(t['repeats'] for t in perf),'timings',
          sum(t['cases'] for t in checks),'checks',sum(t['positions'] for t in checks),'output positions')
if __name__=='__main__':collect(Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/gpu_3b_opt'))
