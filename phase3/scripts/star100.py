"""Fixed 100M horizon, four paired designs."""
from scripts.vsplit_trial import spec, AdaptiveLM, SplitGraph
from scripts.v2_trial import TrialGraph, save, KVTreeLM
from scripts.v2_eval import score, data
from scripts.study import *
ROOT=Path("work")

import argparse,fcntl,time,gc
D=ROOT/'star100'
WEIGHTS=Path('work/star100_weights')
WORK=Path('work/star100_logs')
ARMS=('StarV','Joint','T82','C82')
RUNS=[f'{a}_{6202+i}' for i in range(3) for a in ARMS[i:]+ARMS[:i]]
EXT_ARMS=('StarV','T82','C82')
EXTRA=[f'{a}_{6205+i}' for i in range(5) for a in EXT_ARMS[i%3:]+EXT_ARMS[:i%3]]
def lr(i):
    if i<=100:return .001*i/100
    return .0001+.00045*(1+math.cos(math.pi*(i-100)/(STEPS-100)))
def types(tag):
    assert tag in RUNS+EXTRA
    return (AdaptiveLM,SplitGraph) if tag.split('_')[0] in ARMS[:2] else (KVTreeLM,TrialGraph)

def load_trial(tag):
    model,_=types(tag)
    arm,seed=tag.split('_')
    path=WEIGHTS/(tag+'_final.pt')
    row=json.loads((D/'runs'/(tag+'.json')).read_text())
    assert sha(path)==row['digest']
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['tag']==tag and ck['step']==STEPS and ck['targets']==TOTAL
    m=model(spec(arm),int(seed))
    m.load_state_dict(ck['model'])
    return m.eval()

def train(tag):
    setup()
    model,graph_cls=types(tag)
    for d in (D/'runs',D/'eval',WEIGHTS,WORK):d.mkdir(parents=True,exist_ok=True)
    lock=(WORK/(tag+'.lock')).open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dst=D/'runs'/(tag+'.json')
    final=WEIGHTS/(tag+'_final.pt')
    tmp=WORK/(tag+'.pt')
    if dst.exists():
        load_trial(tag)
        return
    arm,s=tag.split('_')
    seed=int(s)
    torch.manual_seed(seed)
    c=spec(arm)
    x,y,key=prepare()
    assert key=='b62326cda36909868a7e5a6eedc70fee01cacfa14e68adb8b210612a0e31f661'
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
        count=COUNTS[i-1]
        loss,gn=loss.item(),gn.item()
        if not (math.isfinite(loss) and 0<gn<float('inf')):raise ArithmeticError((tag,i))
        opt.step()
        losses.append((count,loss))
        if i%250 and i not in (100,STEPS):continue
        n=sum(k for k,_ in losses)
        r=dict(step=i,count=n,tokens=CURSOR[i],loss=sum(k*l for k,l in losses)/n,
               grad=gn,lr=lr(i),seconds=time.perf_counter()-t)
        if i%1000==0 or i in (100,STEPS):r['mini']=evaluate(m,val)['nll']
        rec['history'].append(r)
        print(tag,i,round(r['loss'],5),round(r.get('mini',0),5),round(n/r['seconds']),flush=True)
        if i%4000==0:
            save(tmp,dict(rec=rec,step=i,model=m.state_dict(),opt=opt.state_dict()))
        losses=[]
        t=time.perf_counter()
    assert sum(r['count'] for r in rec['history'])==TOTAL and all(int(s['step'].item())==STEPS for s in opt.state.values())
    save(final,dict(tag=tag,step=STEPS,targets=TOTAL,model=m.state_dict()))
    rec.update(digest=sha(final),targets=TOTAL,steps=STEPS)
    dump(dst,rec)
    if tmp.exists():tmp.unlink()
    print('DONE',tag,flush=True)


def evaluate_all(RUNS=RUNS):
    setup()
    for tag in RUNS:
        assert (WEIGHTS/(tag+'_final.pt')).exists() and (D/'runs'/(tag+'.json')).exists()
    data.enable_eval(WEIGHTS,RUNS)
    sets={k:evaluation_data(k) for k in ('val','test')}
    for tag in RUNS:
        dst=D/'eval'/(tag+'.json')
        m=load_trial(tag).cuda()
        if dst.exists():continue
        result={k:score(m,v,adaptive=isinstance(m,AdaptiveLM)) for k,v in sets.items()}
        dump(dst,dict(**result,tag=tag,digest=sha(WEIGHTS/(tag+'_final.pt'))))
        print(tag,result['test']['nll'],flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=RUNS+EXTRA+['all','eval','extend','eval-extra'])
    task=parser.parse_args().task
    if task=='eval-extra':evaluate_all(EXTRA)
    elif task=='eval':evaluate_all()
    else:
        for tag in EXTRA if task=='extend' else RUNS if task=='all' else [task]:
            train(tag)
            gc.collect()
            torch.cuda.empty_cache()
