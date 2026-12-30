"""Recompute paired results from fixed endpoints. Requires NumPy but no GPU."""
import csv,json,math,sys
from pathlib import Path
from statistics import mean,stdev
import numpy as np

D=Path(sys.argv[1]) if __name__=='__main__' and len(sys.argv)>1 else Path('work/vsplit')
OLD=D.with_name('v2')
FIRST=tuple(range(6202,6205))
NEW=tuple(range(6205,6210))
EXTRA=('T82','T84','C82')
SPLIT=('Joint','Shallow','StarV','RankV')
TREE=(-1,0,0,1,1,2,2,3)
SHALLOW=(-1,0,0,0,0,2,2,3)
def read(p):
    return json.loads(p.read_text())
def write(name,rows,dest=D):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def work(p,r):
    c=[0]
    for j,t in enumerate(p[1:],1):
        c.append(c[t]+r[j])
    return sum(c)

def design(a):
    k=tuple(range(-1,7)) if a=='C82' else TREE
    v=SHALLOW if a in ('Joint','Shallow') else (-1,)+(0,)*7 if a=='StarV' else k
    vr=(0,2,2,1,3,3,2,1) if a in ('Joint','RankV') else (0,)+(4 if a=='T84' else 2,)*7
    return k,v,vr,work(k,(0,)+(8,)*7)+work(v,vr)

def pct(d):return 100*math.expm1(d)
def contrast(dx,n):
    ds=(dx.sum(1)/n.sum()).tolist()
    d=mean(ds)
    margin={3:4.30265272975,5:2.7764451052,8:2.3646242516}[len(ds)]*stdev(ds)/math.sqrt(len(ds))
    rng=np.random.default_rng(6202)
    boot=[]
    avg=dx.mean(0)
    for _ in range(100):
        ix=rng.integers(len(n),size=(100,len(n)))
        boot.extend(avg[ix].sum(1)/n[ix].sum(1))
    dl,dh=map(pct,np.quantile(boot,[.025,.975]))
    return dict(seeds=len(ds),delta_nll=d,ppl_pct=pct(d),wins=sum(t<0 for t in ds),
                seed_low=pct(d-margin),seed_high=pct(d+margin),doc_low=dl,doc_high=dh,
                within_1pct=int(max(pct(d+margin),dh)<=1))

def main(extended=False):
    dest=D.with_name('v8') if extended else D
    dest.mkdir(parents=True,exist_ok=True)
    candidates=('StarV','Joint','RankV')
    arms8=EXTRA+candidates
    gold=read(OLD/'eval/T82_6202.json')
    records={}
    rows=[]
    checks=[]
    for s in FIRST+NEW:
        for a in (arms8 if extended else EXTRA+(SPLIT if s in FIRST else ())):
            tag=f'{a}_{s}'
            reused=s in FIRST and a in EXTRA
            root=OLD if reused else D
            run=read(root/'runs'/(tag+'.json'))
            rec=read(root/'eval'/(tag+'.json'))
            m=run['meta']
            c=m['config']
            assert rec['digest']==run['digest'] and rec['tag']==m['tag']==tag
            assert m['seed']==s and m['arm']==a and c['delta']==8 and c['window']==32
            assert (c['width'],c['layers'],c['kv_heads'],c['heads'],c['vocab'],c['ff'])==(320,8,5,10,50257,1024)
            k,v,vr,w=design(a)
            assert tuple(m['parents'])==k
            if a in SPLIT:
                assert c['method']=='custom' and tuple(c['vp'])==v and tuple(c['vr'])==vr
                assert tuple(c['kr'])==(0,)+(8,)*7 and tuple(c['custom_parents'])==k
            else:
                assert c['value_rank']==vr[1] and c['method']==('residual' if a=='C82' else 'tree')
            assert m['params']==26532800+(sum(vr)-14)*1760
            assert m['cache']==10*(2048*(64+56+sum(vr))+31*7*64)
            assert m['train_sha']=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
            assert run['steps']==4883 and run['targets']==20000000
            assert max(max(t['grad_max_abs'],t['loss_abs']) for t in run['checks'])<1e-6
            prev=0
            assert [t['step'] for t in run['history']]==[100]+list(range(250,4883,250))+[4883]
            for t in run['history']:
                i=t['step']
                assert t['tokens']==min(i*4096,20000000)==prev+t['count']
                prev=t['tokens']
                assert math.isfinite(t['loss']) and 0<t['grad']<float('inf')
                assert abs(t['lr']-(.0001+.00045*(1+math.cos(math.pi*(i-100)/4783))))<1e-12
            for part,num in [('val',988587),('test',1012718)]:
                q=rec[part]
                assert q['ids']==gold[part]['ids'] and q['targets']==gold[part]['targets']
                assert q['tokens']==sum(q['targets'])==num and len(q['ids'])==len(q['loss_sums'])
                assert abs(sum(q['loss_sums'])/num-q['nll'])<1e-10
            records[a,s]=m,rec,run['history']
            rows.append(dict(arm=a,seed=s,reused=int((s in FIRST or a in EXTRA) if extended else reused),val=rec['val']['nll'],test=rec['test']['nll'],
                             ppl=math.exp(rec['test']['nll']),seconds=sum(t['seconds'] for t in run['history'])))
            weights='work/v2_weights' if reused else 'work/vsplit_weights'
            checks.append(run['digest']+'  '+weights+'/'+tag+'_final.pt')
        assert len({m['common'] for (a,i),(m,_,_) in records.items() if i==s})==1
        assert len({m['init'] for (a,i),(m,_,_) in records.items() if i==s and a not in ('T84','RankV','Joint')})==1
        if extended or s in FIRST:assert records['Joint',s][0]['init']==records['RankV',s][0]['init']
    assert (len(rows),sum(r['reused'] for r in rows))==((48,33) if extended else (36,9))
    write('seeds',rows,dest)
    (dest/'retained.sha256').write_text('\n'.join(checks)+'\n')
    n=np.array(gold['test']['targets'])
    quality,contrasts,curve=[],[],[]
    groups=[('P0-1',FIRST+NEW,EXTRA),('added',NEW,EXTRA),('prior',FIRST,EXTRA),('P0-2',FIRST,('T82',)+SPLIT)]
    if extended:groups=[('all',FIRST+NEW,arms8),('added',NEW,arms8),('prior',FIRST,arms8)]
    for group,seeds,arms in groups:
        test={}
        for a in arms:
            m=records[a,seeds[0]][0]
            test[a]=np.array([records[a,s][1]['test']['loss_sums'] for s in seeds])
            delta=(test[a].sum(1)/n.sum()).tolist()
            val=mean(records[a,s][1]['val']['nll'] for s in seeds)
            quality.append(dict(group=group,arm=a,seeds=len(seeds),targets=20000000,params=m['params'],
               val=val,val_ppl=math.exp(val),test=mean(delta),ppl=math.exp(mean(delta)),nll_sd=stdev(delta),
               cache_mib=m['cache']/2**20,path_rank=design(a)[3]))
            for j,t in enumerate(records[a,seeds[0]][2]):
                if 'mini' in t:
                    y=mean(records[a,s][2][j]['mini'] for s in seeds)
                    curve.append(dict(group=group,arm=a,step=t['step'],targets=t['tokens'],mini_ppl=math.exp(y)))
        pairs=[('T82','T84'),('T82','C82'),('T84','C82')] if group!='P0-2' else [(a,'T82') for a in SPLIT]+[('Joint',b) for b in SPLIT[1:]]
        if extended:
            pairs=[('T82','T84'),('T82','C82')]+[(a,b) for a in candidates for b in EXTRA]+[('Joint','StarV'),('Joint','RankV'),('StarV','RankV')]
        for a,b in pairs:
            contrasts.append(dict(group=group,arm=a,ref=b,**contrast(test[a]-test[b],n),
                cache_pct=100*(records[a,seeds[0]][0]['cache']/records[b,seeds[0]][0]['cache']-1),
                path_pct=100*(design(a)[3]/design(b)[3]-1)))
    if extended:
        write('quality',quality,dest)
        write('pairs',contrasts,dest)
        write('learning',curve,dest)
        print("Validated 48 endpoints")
        return
    interaction=contrast(test['Joint']-test['Shallow']-test['RankV']+test['T82'],n)
    write('interaction',[interaction])
    write('quality',quality)
    write('pairs',contrasts)
    write('learning',curve)
    j=next(t for t in contrasts if t['arm']=='Joint' and t['ref']=='T82')
    timing=j['ppl_pct']<0 or (j['within_1pct'] and j['path_pct']<0)
    print('Verified 36 endpoints. Joint relative PPL',j['ppl_pct'],'Triton gate',bool(timing))
if __name__=='__main__':main()
