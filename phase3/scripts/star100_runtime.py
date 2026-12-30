"""P0-6 paired decode, profiling and BF16 replay checks."""
from scripts import star100 as train, v2_runtime as bench
from scripts.vsplit_runtime import pack, model as prior
from scripts.vsplit_trial import load
from src.models.star_runtime import DeepRuntime, StarRuntime
from collections import defaultdict
import torch,sys,json

D=train.D
ARMS=('StarV','GQA2')
VARIANTS=('relay','fused','keys')
class Fused(DeepRuntime):
    residual_fusion=True
class Keys(StarRuntime):
    residual_fusion=True

def model(a,s):
    return prior(a,s) if a=='GQA2' else train.load_trial(f'{a}_{s}')
def modes(a,b,n):
    return VARIANTS if a=='StarV' else VARIANTS[:2]
def slot(p,b,n,steps,mode):
    if mode=='keys':return Keys(p,b,n,steps)
    return (Fused if mode=='fused' else DeepRuntime)(p,b,n,steps,'relay')

@torch.inference_mode()
def profile():
    torch.manual_seed(45)
    dest=D/'profile'
    dest.mkdir(exist_ok=True)
    for a in ARMS:
        for b,n in [(1,2048),(4,4096)]:
            for mode in modes(a,b,n):
                dst=dest/f'{a}_{mode}_{b}_{n}.json'
                if dst.exists():continue
                p=pack(model(a,6202).bfloat16()).cuda()
                run=slot(p,b,n,32,mode)
                ids=torch.randint(0,50257,(b,n),device='cuda')
                step=ids[:,:1].contiguous()
                def pf():run.prefill(ids)
                def dec():run.decode(step)
                for _ in range(3):pf();dec()
                report=dict(arm=a,mode=mode,batch=b,n=n)
                for phase,op,count in [('prefill',pf,4),('decode',dec,16)]:
                    pf()
                    torch.cuda.synchronize()
                    assert bench.deep_bench.app_count()==1
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                        for _ in range(count):op()
                        torch.cuda.synchronize()
                    groups=defaultdict(lambda:[0.,0.])
                    for e in prof.events():
                        if e.device_type!=torch.autograd.DeviceType.CUDA:continue
                        k=e.name if e.name.startswith('_') else 'other'
                        groups[k][0]+=1/count
                        groups[k][1]+=e.time_range.elapsed_us()/count
                    assert groups and bench.deep_bench.app_count()==1
                    report[phase]=dict(groups)
                train.dump(dst,report)
                print(dst.stem,flush=True)
                del run,p

if __name__=='__main__':
    train.setup()
    D.mkdir(exist_ok=True,parents=True)
    opts=dict(D=D,model=model,modes=modes,pack_model=pack,slot=slot)
    action=sys.argv[1]
    if action=='smoke':
        opts['model']=lambda a,s:load(f'StarV_{s}') if a=='StarV' else prior(a,s)
        for a in ARMS:bench.check(a,6202,True,**opts)
    elif action=='check':
        for s in bench.SEEDS_V2:
            for a in ARMS:bench.check(a,s,**opts)
    elif action=='measure':bench.measure(NAMES=ARMS,variants=VARIANTS,**opts)
    elif action=='profile':profile()
    else:raise ValueError(action)
