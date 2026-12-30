"""Activity attribution using individual CUDA kernels. Report separately from timing."""
import json,sys,torch,time
from collections import defaultdict
from scripts.runtime_io import setup,load,D
from src.models.runtime_bf16 import BF16Runtime,TreeCache
dest=D.parent/'gpu_3b_opt'
def category(name):
    k=name.lower()
    if k.startswith(('_attn','_fused','_read')):return 'attention'
    if k.startswith(('_mm','_proj')) or 'gemm' in k:return 'projection'
    if k.startswith('_norm'):return 'norm'
    if 'cat' in k or 'copy' in k or 'memcpy' in k or k.startswith('_write'):return 'copy_cat_store'
    if 'elementwise' in k or 'vectorized' in k:return 'pointwise'
    return 'others'

def measure(call,n):
    torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(n):call()
    torch.cuda.synchronize()
    wall=(time.perf_counter()-t)*1e6/n
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
        for _ in range(n):call()
        torch.cuda.synchronize()
    g=defaultdict(lambda:[0,0.])
    for ev in pr.events():
        if ev.device_type==torch.autograd.DeviceType.CUDA:
            row=g[category(ev.name)]
            row[0]+=1/n
            row[1]+=ev.time_range.elapsed_us()/n
    assert g,'CUDA events unavailable'
    return dict(wall_us=wall,activity_us=sum(v[1] for v in g.values()),count=sum(v[0] for v in g.values()),groups=dict(g))

@torch.inference_mode()
def run(variant,name):
    m=load(name+'_6205').bfloat16()
    ids=torch.randint(0,50257,(1,2048),device='cuda')
    u=ids[:,:1].contiguous()
    if variant=='original':
        r=BF16Runtime(m)
        def fill():
            nonlocal cache
            cache=TreeCache(m.config)
            r(ids,cache,last=True)
        cache=None
        def step():r(u,cache,last=True)
    else:
        from src.models.graph_runtime import GraphRuntime
        r=GraphRuntime(m,1,2048,32,variant)
        def fill():r.prefill(ids)
        def step():r.decode(u)
    for _ in range(2):fill();step()
    pf=measure(fill,3)
    fill()
    de=measure(step,8)
    data=dict(arm=name,variant=variant,prefill=pf,decode=de)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/f'profile_{name}_{variant}.json').write_text(json.dumps(data,indent=2))
    print(name,variant,'decode',de,flush=True)
if __name__=='__main__':
    setup()
    torch.manual_seed(17)
    for variant in sys.argv[1:]:
        for name in ['treek12v4','gqa2']:run(variant,name)
