"""Offline audit of the decode study. Only the Python standard library is needed."""
from pathlib import Path
from statistics import median
import sys,csv,json,math
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/deep')
arms=('gqa2','treek8v4')
seeds=(6202,6203,6204)
shapes=((1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096))
modes=('compact','pool','solo','group','tiles','split','relay')
def read(name):return json.loads((D/name).read_text())
def write(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in r.items()})
    print(name,len(rows))

def correctness():
    out=[]
    for fname in ('checks','validation'):
        data=read(fname+'.json')+read('relay_'+fname+'.json')
        for a in arms:
            for mode in modes[1:]:
                rows=[r for r in data if (r['arm'],r['mode'])==(a,mode)]
                if fname=='checks':
                    assert len(rows)==11 and {(r['batch'],r['n']) for r in rows}==set(shapes)|{(1,1),(2,31),(2,257),(1,73)}
                else:
                    assert len(rows)==12 and {(r['seed'],r['doc']) for r in rows}=={(s,j) for s in seeds for j in range(4)}
                row=dict(arm=a,mode=mode,source=fname,cases=len(rows),max_abs=max(r['max_abs'] for r in rows))
                for k in ('positions','bad','changed','greedy_tokens','greedy_diff'):
                    row[k]=sum(r.get(k,0) for r in rows)
                row['diverged_sequences']=sum(r.get('greedy_diff',0)>0 for r in rows)
                assert mode=='split' or row['max_abs']==row['bad']==row['changed']==row['greedy_diff']==0
                out.append(row)
    write('correctness',out)

def stats(ts):
    r={}
    for k in ('prefill_ms','decode_ms'):
        x=sorted(t[k] for t in ts)
        assert len(x)==27 and all(math.isfinite(y) and y>0 for y in x)
        r[k]=median(x)
        r[k+'_p10']=x[2]
        r[k+'_p90']=x[-3]
    r['peak_MiB']=max(t['peak'] for t in ts)/2**20
    return r

def timing():
    sums={}
    baseline=[]
    env=set()
    for a in arms+('residualk8v4',):
        ts=[]
        for seed in seeds:
            r=read(f'base/{a}_{seed}_fixed_compact_1_2048.json')
            assert len(r['trials'])==9 and r['seed']==seed and r['steps']==32
            ts+=r['trials']
            sums[a,seed]=ts[-1]['last']
        baseline.append(dict(arm=a,batch=1,length=2048,**stats(ts),cache_prompt_MiB=ts[0]['cache_bytes']/2**20))
    write('dynamic',baseline)
    out=[]
    paired=[]
    for b,n in shapes:
        for mode in modes if (b,n)==(1,2048) else ('pool','tiles','split','relay'):
            for a in arms:
                cells=[]
                for seed in seeds:
                    r=read(f'times/{a}_{seed}_{mode}_{b}_{n}.json')
                    assert tuple(r[k] for k in ('arm','seed','variant','batch','n','steps','warmups'))==(a,seed,mode,b,n,32,10)
                    assert len(r['trials'])==9 and r['capacity']==r['end_capacity']
                    env.add(tuple(r[k] for k in ('gpu','torch','cuda','triton')))
                    for t in r['trials']:
                        assert sums.setdefault((a,seed,b,n,'first'),t['first'])==t['first']
                        if mode!='split':
                            assert sums.setdefault((a,seed,b,n,'last'),t['last'])==t['last']
                            if (b,n)==(1,2048):assert sums[a,seed]==t['last']
                    cells.append(r)
                ts=[t for r in cells for t in r['trials']]
                row=dict(arm=a,batch=b,length=n,mode=mode,exact_required=int(mode!='split'),trials=len(ts),**stats(ts))
                for k in ('reserved','replay_peak'):
                    row[k+'_MiB']=max(t[k] for t in ts)/2**20
                for k in ('capacity','after_setup','init_peak','arena_bytes'):
                    row[k+'_MiB']=max(c[k] for c in cells)/2**20
                pool=[c['graph_mib'] for c in cells]
                row['graph_pool_MiB']=max(pool) if None not in pool else ''
                out.append(row)
                if a=='gqa2':
                    ref=row
                    prev=cells
                else:
                    q=dict(batch=b,length=n,mode=mode)
                    for k in ('prefill_ms','decode_ms','peak_MiB','reserved_MiB','capacity_MiB'):
                        q[k+'_pct']=100*(row[k]/ref[k]-1)
                    for k in ('prefill_ms','decode_ms'):
                        def med(c):return median(t[k] for t in c['trials'])
                        q[k+'_wins']=sum(med(x)<med(y) for x,y in zip(cells,prev))
                    paired.append(q)
    assert len(env)==1
    print(*next(iter(env)))
    write('measurements',out)
    write('paired',paired)

def probe():
    rows=[]
    for r in read('probe.json')+read('relay_probe.json'):
        a,b=r['observed']
        rows.append(dict(arm=r['arm'],mode=r['mode'],prefill_requests=a['requests'],
                         decode_requests=b['requests'],prefill_bytes=a['bytes_requested'],
                         decode_bytes=b['bytes_requested'],events=round(r['decode']['count'],2),
                         activity_us=r['decode']['activity_us']))
    assert len(rows)==14
    write('allocator',rows)

if __name__=='__main__':
    correctness()
    timing()
    probe()
