"""Small independent topology experiment at the matched 20M budget."""
import sys,time,hashlib,math,json
from pathlib import Path
from scripts.study import setup,optimizer,TreeConfig,NativeTreeLM,evaluation_data,dump,sha,torch,tokens,F,new_sample,np
from scripts.graph import Graph
from scripts.evaluate import score
from dataclasses import asdict

DEST=Path('work/runtime')
CK=DEST/'small'
STEPS=4883

def train_data():
    n=20000000
    stream=tokens('train',n+1)
    key=hashlib.sha256(stream.tobytes()).hexdigest()
    a=torch.as_tensor(stream.astype(np.int64),device='cuda')
    x=F.pad(a[:-1],(0,4096*STEPS-n),value=50256).view(STEPS,8,512)
    y=F.pad(a[1:],(0,4096*STEPS-n),value=-100).view(STEPS,8,512)
    return x,y,key

def lr(i):
    if i<=100:return .001*i/100
    return .0001+.00045*(1+math.cos(math.pi*(i-100)/(STEPS-100)))

PARENTS=(-1,0,0,0,1,2,3,3)

def make(method):
    return TreeConfig(method=method,vocab=50257,width=320,layers=8,heads=10,kv_heads=5,
                      delta=8,ff=1024,window=32,custom_parents=PARENTS if method=='custom' else ())

def run(seed,method='custom'):
    setup()
    assert STEPS==4883 and seed in (6202,6203,6204)
    for d in (DEST,CK):d.mkdir(parents=True,exist_ok=True)
    tag=f'{method}_{seed}'
    fp=CK/(tag+'.pt')
    report=DEST/(tag+'.json')
    if report.exists():
        assert sha(fp)==json.loads(report.read_text())['sha256']
        return
    torch.manual_seed(seed)
    c=make(method)
    model=NativeTreeLM(c,seed)
    digest=hashlib.sha256()
    for key,p in model.named_parameters():
        digest.update(key.encode())
        digest.update(p.detach().numpy().tobytes())
    init=digest.hexdigest()
    x,y,stream=train_data()
    assert stream=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
    assert sum(t.numel() for t in model.parameters())==26606720
    model.cuda()
    if not fp.exists():
        opt=optimizer(model)
        g=Graph(model,x[0],y[0])
        check=g.check(x[1],y[1])
        log=[]
        start=time.perf_counter()
        for i in range(1,STEPS+1):
            opt.param_groups[0]['lr']=lr(i)
            loss,gn=g.replay(x[i-1],y[i-1])
            loss,gn=loss.item(),gn.item()
            assert math.isfinite(loss) and math.isfinite(gn) and gn>0
            opt.step()
            if i%250==0 or i in (1,STEPS):
                log.append([i,loss,gn,time.perf_counter()-start])
                print(tag,log[-1],flush=True)
        state=dict(config=asdict(c),stream=stream,init=init,seed=seed,check=check,steps=STEPS,
                   targets=int((y!=-100).sum()),log=log,model=model.state_dict())
        torch.save(state,fp.with_suffix('.tmp'))
        fp.with_suffix('.tmp').replace(fp)
        del opt,g,state
    z=torch.load(fp,weights_only=True,map_location='cpu')
    model.load_state_dict(z.pop('model'))
    assert z['targets']==20_000_000 and z['steps']==STEPS and z['init']==init and z['config']==asdict(c)
    model.eval()
    test=score(model,evaluation_data('test'))
    fresh=score(model,new_sample())
    assert not set(test['ids'])&set(fresh['ids'])
    dump(report,dict(**z,sha256=sha(fp),test=test,fresh=fresh))
    print(tag,'DONE',test['nll'],fresh['nll'],flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:] or ['6202','6203','6204']:
        for method in ('residual','tree','custom'):run(int(arg),method)
