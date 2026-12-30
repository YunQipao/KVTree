"""Rebuild small-model, paired and inference tables from local records. No GPU required."""
import csv,json,math,sys
from pathlib import Path
from statistics import mean,median,stdev
from collections import defaultdict
import numpy as np

D=Path(sys.argv[1]) if __name__=='__main__' and len(sys.argv)>1 else Path('work/v2')
SEEDS=(6202,6203,6204)
ARMS=('T82','T84','T122','C82')
REF={'GQA5':'gqa','T88':'tree','C88':'residual'}
PRIOR=D.parent/'historical_20m'
def read(path):return json.loads(path.read_text())
def write(key,rows):
    with (D/(key+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def pct(x):return 100*math.expm1(x)
def interval(ds):
    t=4.30265272975*stdev(ds)/math.sqrt(3)
    return pct(mean(ds)-t),pct(mean(ds)+t)

def verify():
    result=[]
    checks=[]
    rows={}
    for a in ARMS:
        for s in SEEDS:
            tag=f'{a}_{s}'
            r=read(D/'runs'/(tag+'.json'))
            meta=r['meta']
            c=meta['config']
            assert meta['tag']==tag and meta['seed']==s and meta['arm']==a
            assert c['delta']==int(a[1:-1]) and c['value_rank']==int(a[-1])
            assert c['method']==('tree' if a[0]=='T' else 'residual')
            assert c['window']==32 and c['kv_heads']==5 and c['width']==320
            assert r['steps']==4883 and r['targets']==20000000 and sum(t['count'] for t in r['history'])==20000000
            assert r['history'][-1]['tokens']==20000000 and abs(r['history'][-1]['lr']-.0001)<1e-12
            assert meta['train_sha']=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
            assert all(max(t['grad_max_abs'],t['loss_abs'])<1e-6 for t in r['checks'])
            assert meta['cache']==10*(2048*(64+7*(c['delta']+c['value_rank']))+31*7*64)
            assert meta['params']==26557440+7*5*352*(c['delta']+c['value_rank']-12)
            rows[a,s]=r
            result.append(dict(arm=a,seed=s,params=meta['params'],targets=r['targets'],updates=r['steps'],
                val_mini=r['history'][-1]['mini'],seconds=sum(t['seconds'] for t in r['history']),
                grad_err=max(t['grad_max_abs'] for t in r['checks']),cache=meta['cache'],digest=r['digest']))
            checks.append(r['digest']+'  work/v2_weights/'+tag+'_final.pt')
    for s in SEEDS:
        assert len({rows[a,s]['meta']['common'] for a in ARMS})==1
        assert rows['T82',s]['meta']['init']==rows['C82',s]['meta']['init']
    write('runs',result)
    (D/'retained.sha256').write_text('\n'.join(checks)+'\n')
    return rows

def quality():
    runs=verify()
    base={}
    for a in ARMS:
        for s in SEEDS:
            rec=read(D/'eval'/f'{a}_{s}.json')
            r=runs[a,s]
            assert rec['digest']==r['digest'] and rec['tag']==f'{a}_{s}'
            base[a,s]=rec,r['meta']['params'],r['meta']['cache']
    if (PRIOR/'runs.csv').is_file():
        with open(PRIOR/'runs.csv',encoding='utf-8-sig') as f:
            old={(r['model'].lower(),int(r['seed'])):r for r in csv.DictReader(f)}
        for a,model in REF.items():
            for s in SEEDS:
                row=old['chain' if model=='residual' else model,s]
                tag=f'{model}_{s}'
                r=read(PRIOR/'evaluation'/(tag+'.json'))
                assert row['checkpoint_sha256']==r['sha256'] and int(row['train_targets'])==20000000
                base[a,s]=r,int(row['parameters']),int(row['bf16_bytes'])
    configs=list(dict.fromkeys(a for a,s in base))
    table=[]
    by_seed=[]
    test=base['T82',6202][0]['test']
    for a in configs:
        vals=[]
        tests=[]
        for s in SEEDS:
            x,params,cache=base[a,s]
            for part,n in [('val',988587),('test',1012718)]:
                e=x[part]
                gold=base['T82',6202][0][part]
                assert e['ids']==gold['ids'] and e['targets']==gold['targets'] and e['tokens']==sum(e['targets'])==n
                assert len(e['loss_sums'])==len(e['ids']) and abs(sum(e['loss_sums'])/n-e['nll'])<1e-10
            vals.append(x['val']['nll'])
            tests.append(x['test']['nll'])
            by_seed.append(dict(arm=a,seed=s,val=vals[-1],test=tests[-1],ppl=math.exp(tests[-1])))
        table.append(dict(arm=a,reused=int(a in REF),seeds=3,targets=20000000,params=params,
            val=mean(vals),val_ppl=math.exp(mean(vals)),test=mean(tests),ppl=math.exp(mean(tests)),sd=stdev(tests),
            cache_mib=cache/2**20,vs_GQA2_cache_pct=(cache/4194304-1)*100))
    write('quality',table)
    write('seed_quality',by_seed)
    contrasts=[('T82','T84'),('T82','C82'),('T122','T82'),('T122','T84'),('T84','C82')]
    if 'T88' in configs:contrasts.extend([('T82','T88'),('C82','C88'),('T82','GQA5'),('T84','GQA5'),('T122','GQA5'),('C82','GQA5')])
    n=np.array(test['targets'])
    pairs=[]
    for a,b in contrasts:
        dx=np.array([np.subtract(base[a,s][0]['test']['loss_sums'],base[b,s][0]['test']['loss_sums']) for s in SEEDS])
        ds=(dx.sum(1)/n.sum()).tolist()
        lo,hi=interval(ds)
        rng=np.random.default_rng(6202)
        boot=[]
        for _ in range(100):
            ix=rng.integers(len(n),size=(100,len(n)))
            boot.extend(dx.mean(0)[ix].sum(1)/n[ix].sum(1))
        dl,dh=map(pct,np.quantile(boot,[.025,.975]))
        pairs.append(dict(arm=a,ref=b,delta_nll=mean(ds),ppl_pct=pct(mean(ds)),wins=sum(t<0 for t in ds),
            seed_low=lo,seed_high=hi,doc_low=dl,doc_high=dh,cache_pct=(base[a,6202][2]/base[b,6202][2]-1)*100))
    write('pairs',pairs)

def split():
    d=D/'split'
    choice=read(d/'choice.json')
    assert len(choice['rows'])==105
    rows=[]
    for i in range(1,8):
        for j in range(-1,i):
            vals=[x['nll_delta'] for x in choice['rows'] if x['i']==i and x['parent']==j]
            assert len(vals)==3
            rows.append(dict(layer=i,parent=j,delta_nll=mean(vals),ppl_pct=pct(mean(vals))))
    write('v_edges',rows)
    table=[]
    for mode in ('scratch','warm'):
        stop=read(d/f'{mode}_stop.json')
        grouped=defaultdict(dict)
        for f in d.glob(mode+'_*.json'):
            if f.name.endswith('_stop.json'):continue
            x=read(f)
            assert x['train_targets']==(2097152 if mode=='scratch' else 524288)
            assert abs(sum(x['loss_sums'])/sum(x['targets'])-x['nll'])<1e-10
            assert max(x['check']['grad_max_abs'],x['check']['loss_abs'])<1e-6
            grouped[x['name']][x['seed']]=x
        assert set(grouped['base'])==set(SEEDS)
        def work(p,r):
            h=[]
            for i,j in enumerate(p):h.append(h[j]+r[i] if j>=0 else 0)
            return sum(h)
        for name,group in sorted(grouped.items()):
            c=group[6202]['config']
            assert sum(c['vr'])==14 and sum(c['kr'])==56
            for s,x in group.items():
                assert x['config']==c and x['targets']==grouped['base'][s]['targets']
            ds=[x['nll']-grouped['base'][s]['nll'] for s,x in group.items()]
            assert len(ds)==3 or name in stop
            lo,hi=interval(ds) if len(ds)==3 else ('','')
            k,v=c['custom_parents'],c['vp']
            w=work(k,c['kr'])+work(v,c['vr'])
            table.append(dict(mode=mode,arm=name,seeds=len(ds),stopped=int(name in stop),
                k=' '.join(map(str,k)),v=' '.join(map(str,v)),vr=' '.join(map(str,c['vr'][1:])),
                work=w,ppl=math.exp(mean(x['nll'] for x in group.values())),ppl_pct=pct(mean(ds)),
                wins=sum(t<0 for t in ds),seed_low=lo,seed_high=hi,
                passed=int(len(ds)==3 and name not in stop and w<130 and pct(mean(ds))<=1 and sum(pct(t)<=1 for t in ds)>=2)))
    write('split_quality',table)

def performance():
    stress=read(D/'stress.json')
    assert len(stress)==72 and sum(r['positions'] for r in stress)==5940
    assert all(r['mismatch']==0 and r['max_abs']==0 for r in stress)
    write('stress_checks',[dict(mode='prefix',batch=b,length=n,trials=36,
          positions=sum(r['positions'] for r in stress if r['batch']==b),
          mismatch=sum(r['mismatch'] for r in stress if r['batch']==b))
          for b,n in ((1,8000),(4,4096))])
    d=defaultdict(list)
    expected={}
    for f in (D/'checks').glob('*.json'):
        for r in read(f):
            assert r['max_abs']==r['repeated']==r['changed']==0
            d[r['arm'],r['mode']].append(r)
            expected[r['arm'],r['mode'],r['batch'],r['length']]=r['capacity'],r['scratch']
    assert len(d)==7
    out=[]
    for (a,m),g in sorted(d.items()):
        assert sum(r['greedy'] for r in g)==384 and {r['seed'] for r in g}==set(SEEDS)
        out.append(dict(arm=a,mode=m,**{key:sum(r[key] for r in g) for key in ['positions','mismatch','repeated','greedy','changed']}))
    write('checks',out)
    groups=defaultdict(dict)
    for f in (D/'times').glob('*.json'):
        x=read(f)
        k=x['arm'],x['variant'],x['batch'],x['n']
        assert expected[k][0]==x['capacity']==x['end_capacity']
        assert len(x['trials'])==9 and x['steps']==32 and x['warmups']==10
        assert x['seed'] not in groups[k]
        groups[k][x['seed']]=x['trials']
    assert len(groups)==33
    rows=[]
    for k,g in sorted(groups.items()):
        a,m,b,n=k
        assert sorted(g)==list(SEEDS)
        for s,rr in g.items():
            for key in ('first','last'):assert all(t[key]==groups[a,'relay',b,n][s][0][key] for t in rr)
        def values(arm,mode,key):
            return [t[key] for v in groups[arm,mode,b,n].values() for t in v]
        dt=values(a,m,'decode_ms')
        row=dict(arm=a,mode=m,batch=b,length=n,trials=len(dt),prefill_ms=median(values(a,m,'prefill_ms')),
                 decode_ms=median(dt),p10=float(np.quantile(dt,.1)),p90=float(np.quantile(dt,.9)),
                 throughput=1000*b/median(dt),peak_mib=max(values(a,m,'peak'))/2**20,
                 reserved_mib=max(values(a,m,'reserved'))/2**20,kv_mib=expected[k][0]/2**20,
                 scratch_mib=expected[k][1]/2**20)
        rows.append(row)
    write('performance',rows)
    pairs=[]
    for row in rows:
        a,m,b,n=[row[q] for q in ('arm','mode','batch','length')]
        if a!='T82':continue
        for ref,rm in ([('T82','relay')] if m=='prefix' else [('T84',m),('GQA2',m)]):
            gold=next(t for t in rows if (t['arm'],t['mode'],t['batch'],t['length'])==(ref,rm,b,n))
            pairs.append(dict(arm=a,mode=m,ref=ref,ref_mode=rm,batch=b,length=n,
                  **{key+'_pct':100*(row[key]/gold[key]-1) for key in ('prefill_ms','decode_ms','peak_mib','reserved_mib','kv_mib')}))
    write('speed_pairs',pairs)
if __name__=='__main__':
    quality()
    split()
    performance()
    print('Validated all tables')
