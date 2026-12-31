"""Matched 100M endpoints and optional earlier baselines. Offline with NumPy."""
from scripts.vsplit_summary import contrast, read, write, FIRST, design
from pathlib import Path
from statistics import mean,stdev,median
import math,sys,numpy as np

D=Path('work/star100')
OUT=D.with_name('p079')
OUT.mkdir(exist_ok=True,parents=True)
NEW=('StarV','T82','C82')
PRIOR=dict(GQA5=('plus','gqa'),MQA=('p0base','mqa'),CLA=('p0base','cla2'))
def output(name,rows):write(name,rows,OUT)
def quality(cohort,seeds_in):
    gold=read(D/'eval/StarV_6202.json')
    meta={}
    rows=[]
    seeds=[]
    digests=[]
    test={}
    cache={}
    for arm in (*NEW,*PRIOR):
        if arm=='GQA5' and seeds_in!=FIRST:continue
        xs=[]
        vals=[]
        for s in seeds_in:
            tag=f'{arm}_{s}'
            if arm in NEW:
                r=read(D/'runs'/(tag+'.json'))
                m=r['meta']
                meta[arm,s]=m
                x=read(D/'eval'/(tag+'.json'))
                assert m['tag']==x['tag']==tag and r['digest']==x['digest']
                assert m['train_sha']=='b62326cda36909868a7e5a6eedc70fee01cacfa14e68adb8b210612a0e31f661'
                assert m['params']==26532800 and m['cache']==2883200
                k,v,vr,w=design(arm)
                assert tuple(m['parents'])==k and m['config']['delta']==8
                if arm in ('StarV','Joint'):
                    assert tuple(m['config']['vp'])==v and tuple(m['config']['vr'])==vr
                else:assert m['config']['value_rank']==2
                assert r['steps']==24416 and r['targets']==100000000
                assert all(t['grad_max_abs']<1e-6 and t['loss_abs']<1e-6 for t in r['checks'])
                prev=0
                for t in r['history']:
                    i=t['step']
                    assert math.isfinite(t['loss']) and 0<t['grad']<float('inf')
                    assert abs(t['lr']-(.0001+.00045*(1+math.cos(math.pi*(i-100)/24316))))<1e-12
                    assert t['tokens']==prev+t['count']
                    prev=t['tokens']
                assert prev==100000000 and i==24416
                digests.append(r['digest']+'  work/star100_weights/'+tag+'_final.pt')
                cache[arm]=m['cache']/2**20
            else:
                group,label=PRIOR[arm]
                base=D.parent/('history_plus' if group=='plus' else 'runs')
                path=base/'evaluation'/f'{label}_{s}.json'
                assert path.exists(),path
                x=read(path)
                cache[arm]=x['bytes_2048']['torch.bfloat16']/2**20
            for part,n in [('val',988587),('test',1012718)]:
                q=x[part]
                assert q['ids']==gold[part]['ids'] and q['targets']==gold[part]['targets']
                assert sum(q['targets'])==q['tokens']==n and abs(sum(q['loss_sums'])/n-q['nll'])<1e-9
            xs.append(x['test']['loss_sums'])
            vals.append(x['val']['nll'])
            seeds.append(dict(arm=arm,seed=s,ppl=math.exp(x['test']['nll']),nll=x['test']['nll']))
        if not xs:continue
        assert len(xs)==len(seeds_in)
        n=np.array(gold['test']['targets'])
        test[arm]=np.array(xs)
        y=(test[arm].sum(1)/n.sum()).tolist()
        rows.append(dict(arm=arm,historical=int(arm not in NEW),seeds=len(xs),targets=100000000,val_ppl=math.exp(mean(vals)),
                         nll=mean(y),ppl=math.exp(mean(y)),sd=stdev(y),cache_mib=cache[arm]))
    for s in seeds_in:
        assert len({meta[a,s]['common'] for a in NEW})==1
        assert len({meta[a,s]['init'] for a in ('T82','C82','StarV')})==1
    pairs=[]
    for a in NEW:
        for b in test:
            if a==b:continue
            pairs.append(dict(arm=a,ref=b,cache_pct=100*(cache[a]/cache[b]-1),**contrast(test[a]-test[b],n)))
    curve=[]
    for a in NEW:
        h=[read(D/'runs'/f'{a}_{s}.json')['history'] for s in seeds_in]
        for group in zip(*h):
            if 'mini' not in group[0]:continue
            assert len({q['tokens'] for q in group})==1
            curve.append(dict(arm=a,step=group[0]['step'],targets=group[0]['tokens'],
                              mini_ppl=math.exp(mean(q['mini'] for q in group))))
    output(cohort+'_learning',curve)
    output(cohort+'_quality',rows)
    output(cohort+'_seeds',seeds)
    output(cohort+'_pairs',pairs)
    (OUT/(cohort+'_retained.sha256')).write_text('\n'.join(digests)+'\n')
    print(cohort,len(digests),'verified endpoints')
def perf():
    D=OUT
    rows=[]
    checks=[]
    profiles=[]
    for a in (*NEW,*PRIOR):
        for mode in (('relay','fused','keys','narrow','tail') if a=='StarV' else ('relay',)):
            exact=[q for s in FIRST for q in read(D/'checks'/f'{a}_{s}.json') if q['mode']==mode]
            assert len(exact)==36 and all(q['mismatch']==q['max_abs']==q['repeated']==q['changed']==0 for q in exact)
            checks.append(dict(arm=a,mode=mode,**{k:sum(q[k] for q in exact) for k in ['positions','mismatch','repeated','greedy','changed']}))
            for b,n in ((1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096)):
                trials=[]
                for s in FIRST:
                    r=read(D/'times'/f'{a}_{s}_{mode}_{b}_{n}.json')
                    assert (r['arm'],r['variant'],r['seed'],r['batch'],r['n'])==(a,mode,s,b,n)
                    assert len(r['trials'])==9 and r['warmups']==10 and r['steps']==32
                    cap=b*2*dict(GQA5=(n+32)*2560,MQA=(n+32)*512,CLA=1280*(n+64)).get(a,5*((n+32)*134+7*32*64))
                    assert r['capacity']==r['end_capacity']==cap
                    ref=read(D/'times'/f'{a}_{s}_relay_{b}_{n}.json')['trials'][0]
                    assert all(t['first']==ref['first'] and t['last']==ref['last'] for t in r['trials'])
                    trials.extend(r['trials'])
                def vals(k):return [t[k] for t in trials]
                dt=median(vals('decode_ms'))
                rows.append(dict(arm=a,mode=mode,batch=b,length=n,trials=len(trials),prefill_ms=median(vals('prefill_ms')),
                       decode_ms=dt,total_ms=median(t['prefill_ms']+32*t['decode_ms'] for t in trials),throughput=b*1000/dt,peak_mib=max(vals('peak'))/2**20,reserved_mib=max(vals('reserved'))/2**20,
                       kv_mib=cap/2**20,scratch_mib=max(q['scratch'] for q in exact if q['batch']==b and q['length']==n)/2**20))
                if (b,n) in [(1,2048),(4,4096)]:
                    profile=read(D/'profile'/f'{a}_{mode}_{b}_{n}.json')
                    for phase in ('prefill','decode'):
                        items=profile[phase]
                        total=sum(t[1] for t in items.values())
                        for kernel,(count,us) in items.items():
                            profiles.append(dict(arm=a,mode=mode,batch=b,length=n,phase=phase,kernel=kernel,calls=count,us=us,pct=us/total*100))
    output('performance',rows)
    output('checks',checks)
    output('profile',profiles)
    print('Verified',len(rows)*27,'trials')
if __name__=='__main__':
    quality('first',FIRST)
    if 'first' not in sys.argv:
        quality('added',tuple(range(6205,6210)))
        quality('all',tuple(range(6202,6210)))
    if 'perf' in sys.argv:perf()
