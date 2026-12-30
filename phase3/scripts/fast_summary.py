"""Summarize paired endpoint experiments. Python standard library only."""
from pathlib import Path
from statistics import mean,median
import csv,json,math,sys

D=Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/fast')
arms=('treek8v4','treek12v4','gqa2')
seeds=(6202,6203,6204)
dims=((1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096))
variants=('hybrid','packed','ordered','arena','compact')
def read(name):
    return json.loads((D/name).read_text())
def write(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in r.items()})
    print(name,len(rows))
def bench():
    results=[]
    pairs=[]
    index={}
    sums={}
    env=set()
    for b,n in dims:
        for mode in variants if (b,n)==(1,2048) else ('hybrid','arena','compact'):
            for a in arms[::-1]:
                entries=[]
                for seed in seeds:
                    r=read(f'times/{a}_{seed}_{mode}_{b}_{n}.json')
                    assert (a,seed,mode,b,n,32)==tuple(r[k] for k in ('arm','seed','variant','batch','n','steps'))
                    assert len(r['trials'])==9 and r['capacity']==r['end_capacity']
                    env.add(tuple(r[k] for k in ('gpu','torch','cuda','triton')))
                    for t in r['trials']:
                        y=t['first'],t['last']
                        assert all(map(math.isfinite,y)) and sums.setdefault((a,seed,b,n),y)==y
                    entries.append(r)
                row=dict(arm=a,batch=b,length=n,mode=mode,seeds=3,trials=27)
                trials=[t for r in entries for t in r['trials']]
                for k in ('prefill_ms','decode_ms'):
                    values=sorted(t[k] for t in trials)
                    assert all(math.isfinite(x) and x>0 for x in values)
                    row[k]=median(values)
                    row[k+'_p10']=values[2]
                    row[k+'_p90']=values[-3]
                for k in ('peak','reserved','replay_peak'):
                    row[k+'_MiB']=max(t[k] for t in trials)/2**20
                for k in ('capacity','arena_bytes','base','after_setup','init_peak'):
                    row[k+'_MiB']=max(r[k] for r in entries)/2**20
                row['setup_ms']=median(r['setup_ms'] for r in entries)
                results.append(row)
                index[a,b,n,mode]=entries
                if a=='gqa2':
                    ref=row
                    continue
                comp=dict(arm=a,batch=b,length=n,mode=mode)
                for k in ('prefill_ms','decode_ms','peak_MiB','reserved_MiB','capacity_MiB'):
                    comp[k+'_pct']=100*(row[k]/ref[k]-1)
                for k in ('prefill_ms','decode_ms'):
                    def value(r):return median(t[k] for t in r['trials'])
                    comp[k+'_wins']=sum(value(x)<value(y) for x,y in zip(entries,index['gqa2',b,n,mode]))
                pairs.append(comp)
    assert len(env)==1
    print(*next(iter(env)))
    write('measurements',results)
    write('paired',pairs)
def quality():
    loss=read('accuracy.json')
    rows=[]
    for a in arms:
        r=dict(arm=a,seeds=3)
        for split in ('test','fresh','unseen'):
            ns=[loss[f'{a}_{s}'][split] for s in seeds]
            ref=[loss[f'gqa2_{s}'][split] for s in seeds]
            r[split+'_ppl']=math.exp(mean(ns))
            r[split+'_pct']=100*math.expm1(mean(ns)-mean(ref))
            r[split+'_wins']=sum(x<y for x,y in zip(ns,ref))
        rows.append(r)
    write('quality',rows)
def check():
    rows=[]
    for a in arms:
        for mode in variants:
            samples=[r for r in read(a+'_checks.json') if r['mode']==mode]
            assert len(samples)==11 and len({(r['batch'],r['length']) for r in samples})==11
            assert all(r['max_abs']==r['bad']==r['changed']==0 for r in samples)
            rows.append(dict(arm=a,mode=mode,source='boundary',cases=len(samples),
                             positions=sum(r['positions'] for r in samples),max_abs=0,greedy=0,changed=0))
        for mode,file in [('arena','validation.json'),('compact','compact_validation.json')]:
            docs=[r for r in read(file) if r['arm']==a]
            assert len(docs)==6 and {(r['seed'],r['doc']) for r in docs}=={(s,j) for s in seeds for j in range(2)}
            assert all(r['max_abs']==r['changed']==0 and r['positions']==33 and r['greedy_steps']==32 for r in docs)
            rows.append(dict(arm=a,mode=mode,source='validation',cases=6,positions=198,max_abs=0,greedy=192,changed=0))
    write('correctness',rows)
def profiles():
    rows=[]
    for a in arms:
        for mode in variants:
            p=read(f'profile_{a}_{mode}.json')
            assert p['arm']==a and p['variant']==mode
            for phase in ('prefill','decode'):
                v=p[phase]
                row=dict(arm=a,mode=mode,phase=phase,events=round(v['count'],2),activity_us=v['activity_us'])
                for k in ('projection','attention','norm','pointwise','copy_cat_store','others'):
                    row[k+'_us']=v['groups'].get(k,[0,0])[1]
                rows.append(row)
    write('profile',rows)
def confirm():
    rows=[]
    for arm in arms:
        trials=[]
        for seed in seeds:
            r=read(f'confirm/{arm}_{seed}.json')
            ref=read(f'times/{arm}_{seed}_compact_1_2048.json')
            for key in ('arm','seed','batch','n','variant','steps','capacity','gpu','cuda','triton','torch'):
                assert r[key]==ref[key]
            assert len(r['trials'])==15
            for t in r['trials']:
                assert all(t[k]==ref['trials'][0][k] for k in ('first','last'))
            trials.extend(r['trials'])
        row=dict(arm=arm,batch=1,length=2048,mode='compact',warmups=15,trials=len(trials))
        for k in ('prefill_ms','decode_ms'):
            x=sorted(t[k] for t in trials)
            row[k]=median(x)
            row[k+'_p10']=x[4]
            row[k+'_p90']=x[-5]
        row['peak_MiB']=max(t['peak'] for t in trials)/2**20
        rows.append(row)
    write('confirmation',rows)

if __name__=='__main__':
    bench()
    quality()
    check()
    profiles()
    confirm()
