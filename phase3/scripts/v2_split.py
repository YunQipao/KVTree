"""Explore V-only tree selection, a reverse intervention and fixed-budget ranks."""
import itertools,statistics,sys
from dataclasses import replace
from scripts.v2_trial import *
from src.models.adaptive_tree import AdaptiveLM,AdaptiveConfig
from scripts.fast_io import load as mature

A=D/'split'
BASE=(-1,0,0,1,1,2,2,3)
SHORT=BASE[:-1]+(1,)
STAR=(-1,)+(0,)*7
def config_for(k=BASE,v=BASE,vr=(0,)+(2,)*7):
    return AdaptiveConfig(method='custom',window=32,vocab=50257,width=320,layers=8,heads=10,kv_heads=5,
        delta=8,ff=1024,custom_parents=tuple(k),vp=tuple(v),kr=(0,)+(8,)*7,vr=tuple(vr))

def costs(p,r):
    ds=[]
    work=[]
    for i,j in enumerate(p):
        ds.append(0 if j<0 else ds[j]+1)
        work.append(0 if j<0 else work[j]+r[i])
    return max(ds),sum(ds),sum(work)

@torch.inference_mode()
def calibrate():
    rows=[]
    text=torch.tensor(tokens('probe_val',49153)[32768:].astype(np.int64),device='cuda')
    x,y=text[:-1].view(-1,512),text[1:].view(-1,512)
    def score(m):
        return statistics.mean(float(F.cross_entropy(m(i).flatten(0,1),j.flatten())) for i,j in zip(x.split(4),y.split(4)))
    for s in SEEDS_V2:
        src=mature(f'treek8v4_{s}').cuda()
        cfg=config_for(vr=(0,)+(4,)*7)
        m=AdaptiveLM(cfg,s).eval().cuda()
        m.load_state_dict(src.state_dict())
        assert torch.equal(src(x[:1]),m(x[:1]))
        base=score(m)
        for i in range(1,8):
            for j in range(i):
                p=list(BASE)
                p[i]=j
                m.config=replace(cfg,vp=tuple(p)).validate()
                delta=0. if j==BASE[i] else score(m)-base
                rows.append(dict(seed=s,i=i,parent=j,nll_delta=delta))
            m.config=cfg
            u=m.weights[f'l{i}_uv']
            saved=u.clone()
            u.zero_()
            rows.append(dict(seed=s,i=i,parent=-1,nll_delta=score(m)-base))
            u.copy_(saved)
        print('calibrated',s,base,flush=True)
        del m,src
    e={(i,j):statistics.mean(t['nll_delta'] for t in rows if t['i']==i and t['parent']==j)
       for i in range(1,8) for j in range(-1,i)}
    trees=[]
    for ps in itertools.product(*(range(i) for i in range(1,8))):
        p=(-1,)+ps
        mx,hops,_=costs(p,(0,)+(2,)*7)
        if mx<=2 and hops<=10:
            trees.append((sum(e[i,p[i]] for i in range(1,8)),hops,p))
    delta,hops,winner=min(trees)
    uses=[1]*8
    for i in range(7,0,-1):uses[BASE[i]]+=uses[i]
    order=sorted(range(1,8),key=lambda i:e[i,-1]/uses[i],reverse=True)
    ranks=[0]+[[3,3,2,2,2,1,1][order.index(i)] for i in range(1,8)]
    assert sum(ranks)==14 and len(rows)==105
    summary=dict(v=winner,rank=ranks,candidates=len(trees),estimate=delta,hops=hops)
    print(summary,flush=True)
    dump(A/'choice.json',dict(**summary,rows=rows))

def candidates():
    sel=json.loads((A/'choice.json').read_text())
    v,r=sel['v'],sel['rank']
    models=dict(base=config_for(),v7=config_for(v=SHORT),k7=config_for(k=SHORT),
        vpick=config_for(v=v),vstar=config_for(v=STAR),vrank=config_for(vr=r),both=config_for(v=v,vr=r))
    if tuple(v)==STAR:del models['vstar']
    return models

class SplitGraph(Graph):
    def compute(self):
        self.m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=self.m(self.x,self.ops)
        loss=F.cross_entropy(z.flatten(0,1).float(),self.y.flatten())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.m.parameters(),1.)
        return loss.detach(),norm

def heldout():
    x,y,keys,lens,ids=evaluation_data('val')
    first=np.unique(keys,return_index=True)[1][256:384]
    assert len(first)==128
    idx=torch.tensor(first,device=x.device)
    return x[idx],y[idx],np.arange(128),np.minimum(lens[256:384],512),ids[256:384]

@torch.no_grad()
def init(m,src):
    for key,t in m.weights.items():
        if t.shape==src.weights[key].shape:t.copy_(src.weights[key])
    for i,r in enumerate(m.config.vr):
        if not i or r==2:continue
        a,b=f'l{i}_dv',f'l{i}_uv'
        u=src.weights[b]
        d=src.weights[a].view(320,5,2).transpose(0,1)
        dn=m.weights[a].view(320,5,r).transpose(0,1)
        up=m.weights[b]
        if r<2:
            basis=torch.linalg.eigh((u@u.mT).cpu().double())[1][:,:,-r:].float().cuda()
            dn.copy_(d@basis)
            up.copy_(basis.mT@u)
        else:
            dn[:,:,:2].copy_(d)
            up.zero_()
            up[:,:2].copy_(u)

def fit(mode,name,c,s,src,x,y,val):
    torch.manual_seed(s)
    m=AdaptiveLM(c,s).cuda()
    if src is not None:
        init(m,src)
        if name=='base':
            with torch.inference_mode():assert torch.equal(src(x[:1,0]),m(x[:1,0]))
    opt=optimizer(m)
    graph=SplitGraph(m,x[0],y[0])
    check=graph.check(x[1],y[1])
    count=len(x)
    for i,(a,b) in enumerate(zip(x,y),1):
        rate=.00002 if src is not None else (.001*i/100 if i<=100 else .0001+.00045*(1+math.cos(math.pi*(i-100)/(count-100))))
        opt.param_groups[0]['lr']=rate
        loss,gn=graph.replay(a,b)
        assert math.isfinite(loss.item()) and 0<gn.item()<float('inf')
        opt.step()
    del opt,graph
    m.zero_grad(set_to_none=True)
    result=evaluate(m,val)
    result.pop('ids')
    return dict(name=name,seed=s,mode=mode,config=asdict(c),check=check,train_targets=count*4096,**result)

def reference(seed):
    return None

def screen(mode):
    warm=mode=='warm'
    steps=128 if warm else 512
    val=heldout() if warm else evaluation_data('val',mini=True)
    text=torch.tensor(tokens('probe_train' if warm else 'train',steps*4096+1).astype(np.int64),device='cuda')
    x,y=text[:-1].view(steps,8,512),text[1:].view(steps,8,512)
    stop=set()
    if warm:
        stop.update(json.loads((A/'scratch_stop.json').read_text()))
    for s in SEEDS_V2:
        src=load_trial(f'T82_{s}').cuda() if warm else None
        for name,c in candidates().items():
            if name in stop:continue
            dst=A/f'{mode}_{name}_{s}.json'
            if not dst.exists():
                row=reference(s) if not warm and name=='base' else None
                if row is None:row=fit(mode,name,c,s,src,x,y,val)
                dump(dst,row)
            rec=json.loads(dst.read_text())
            if name=='base':baseline=rec
            assert rec['targets']==baseline['targets']
            gap=100*math.expm1(rec['nll']-baseline['nll'])
            if gap>3:stop.add(name)
            print(mode,s,name,round(rec['nll'],6),round(gap,4),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    dump(A/(mode+'_stop.json'),sorted(stop))

if __name__=='__main__':
    setup_trial()
    A.mkdir(exist_ok=True)
    if sys.argv[1]=='select':calibrate()
    elif sys.argv[1] in ('scratch','warm'):screen(sys.argv[1])
    else:raise ValueError('expected select, scratch or warm')
