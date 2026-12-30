"""Matched 20M targets. Each process owns one independent training run."""
import argparse, fcntl, gc, time
from scripts.v2_data import *
from scripts.graph import Graph
from src.models.native_tree_kv import KVConfig, KVTreeLM, forward as split_forward

D=ROOT/'v2'
WEIGHTS=Path('work/v2_weights')
WORK=Path('work/v2_temp')
ARMS={'T82':('tree',8,2),'T84':('tree',8,4),'T122':('tree',12,2),'C82':('residual',8,2)}
SEEDS_V2=(6202,6203,6204)
RUNS=[f'{a}_{s}' for i,s in enumerate(SEEDS_V2) for a in list(ARMS)[i:]+list(ARMS)[:i]]

def setup_trial():
    setup()
    assert (TOTAL,STEPS,B,T)==(20000000,4883,8,512)
    for d in [D,D/'runs',D/'eval',WEIGHTS,WORK]:d.mkdir(parents=True,exist_ok=True)

def spec(arm):
    method,r,v=ARMS[arm]
    return KVConfig(method=method,window=32,vocab=50257,width=320,layers=8,heads=10,kv_heads=5,delta=r,value_rank=v,ff=1024)

class TrialGraph(Graph):
    def compute(self):
        self.m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=split_forward(self.m.config,self.m.weights,self.ops,self.x)
        loss=F.cross_entropy(z.flatten(0,1).float(),self.y.flatten())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.m.parameters(),1.)
        return loss.detach(),norm

def save(path,payload):
    temp=path.with_suffix('.tmp')
    torch.save(payload,temp)
    os.replace(temp,path)

def load_trial(tag, *, D=D, WEIGHTS=WEIGHTS, spec=spec, model=KVTreeLM):
    arm,seed=tag.split('_')
    path=WEIGHTS/(tag+'_final.pt')
    row=json.loads((D/'runs'/(tag+'.json')).read_text())
    assert sha(path)==row['digest']
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['tag']==tag and ck['step']==STEPS and ck['targets']==TOTAL
    m=model(spec(arm),int(seed))
    m.load_state_dict(ck['model'])
    return m.eval()

def train(tag, *, D=D, WEIGHTS=WEIGHTS, WORK=WORK, spec=spec, model=KVTreeLM, graph_cls=TrialGraph):
    setup_trial()
    for d in (D/'runs',D/'eval',WEIGHTS,WORK):d.mkdir(parents=True,exist_ok=True)
    lock=(WORK/(tag+'.lock')).open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dst=D/'runs'/(tag+'.json')
    final=WEIGHTS/(tag+'_final.pt')
    tmp=WORK/(tag+'.pt')
    if dst.exists():
        load_trial(tag,D=D,WEIGHTS=WEIGHTS,spec=spec,model=model)
        return
    arm,s=tag.split('_')
    seed=int(s)
    torch.manual_seed(seed)
    c=spec(arm)
    x,y,key=train_data()
    assert key=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
    val=evaluation_data('val',mini=True)
    m=model(c,seed)
    common,allp=hashlib.sha256(),hashlib.sha256()
    for k,p in m.named_parameters():
        raw=k.encode()+p.detach().numpy().tobytes()
        allp.update(raw)
        if not k.endswith(('_dk','_dv','_uk','_uv')):common.update(raw)
    meta=dict(tag=tag,seed=seed,arm=arm,params=sum(p.numel() for p in m.parameters()),
              cache=c.expected_cache(2048,1,2),config=asdict(c),parents=c.parents,train_sha=key,
              init=allp.hexdigest(),common=common.hexdigest(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    m.cuda()
    opt=optimizer(m)
    start=0
    if tmp.exists():
        state=torch.load(tmp,weights_only=True,map_location='cpu')
        rec=state['rec']
        assert rec['meta']==meta
        start=state['step']
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        del state
    else:rec=dict(meta=meta,history=[],checks=[])
    graph=graph_cls(m,x[0],y[0])
    rec['checks'].append(graph.check(x[1],y[1]))
    print(tag,'start',start,rec['checks'][-1],flush=True)
    if not start:rec['initial']=evaluate(m,val)['nll']
    losses=[]
    t=time.perf_counter()
    for i in range(start+1,STEPS+1):
        m.train()
        opt.param_groups[0]['lr']=lr(i)
        loss,gn=graph.replay(x[i-1],y[i-1])
        count=min(SIZE,TOTAL-(i-1)*SIZE)
        loss,gn=loss.item(),gn.item()
        if not (math.isfinite(loss) and 0<gn<float('inf')):raise ArithmeticError((tag,i))
        opt.step()
        losses.append((count,loss))
        if i%250 and i not in (100,STEPS):continue
        n=sum(k for k,_ in losses)
        r=dict(step=i,count=n,tokens=min(TOTAL,i*SIZE),loss=sum(k*l for k,l in losses)/n,
               grad=gn,lr=lr(i),seconds=time.perf_counter()-t)
        if i%1000==0 or i in (100,STEPS):r['mini']=evaluate(m,val)['nll']
        rec['history'].append(r)
        print(tag,i,round(r['loss'],5),round(r.get('mini',0),5),round(n/r['seconds']),flush=True)
        if i%1000==0:
            save(tmp,dict(rec=rec,step=i,model=m.state_dict(),opt=opt.state_dict()))
        losses=[]
        t=time.perf_counter()
    assert sum(r['count'] for r in rec['history'])==TOTAL and all(int(s['step'].item())==STEPS for s in opt.state.values())
    save(final,dict(tag=tag,step=STEPS,targets=TOTAL,model=m.state_dict()))
    rec.update(digest=sha(final),targets=TOTAL,steps=STEPS)
    dump(dst,rec)
    if tmp.exists():tmp.unlink()
    print('DONE',tag,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag',choices=RUNS)
    train(ap.parse_args().tag)
