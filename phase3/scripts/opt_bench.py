"""Synchronized full-vocabulary prefill and 32 decode updates. One GPU process."""
import gc,json,random,statistics,subprocess,sys,time
import torch,triton
from src.models.graph_runtime import GraphRuntime
from src.models.runtime_bf16 import BF16Runtime,TreeCache
from scripts.runtime_io import setup,load,D
from src.models.native_tree import ops
from scripts.runtime_bench import app_count

DEST=D.parent/'gpu_3b_opt'/'times'
SHAPES=[(1,2048),(1,128),(1,512),(4,512),(4,2048)]
ARMS=['treek12v4','gqa2']
VARS=['original','prealloc','fused','graph','parallel','hybrid']

def now():return time.perf_counter_ns()*1e-6
def sync():torch.cuda.synchronize()
@torch.inference_mode()
def bench(model,b,n,variant,seed,arm):
    gc.collect()
    sync()
    torch.cuda.empty_cache()
    assert app_count()==1
    x=torch.randint(0,50257,(b,n+32),generator=torch.Generator().manual_seed(19+b+n)).cuda()
    prompt=x[:,:n].contiguous()
    steps=list(x[:,n:].split(1,1))
    sync()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start=now()
    if variant=='original':
        run=BF16Runtime(model)
        kv=None
        def pf():
            nonlocal kv
            kv=None
            kv=TreeCache(model.config)
            return run(prompt,kv,last=True)
        def dec(u):return run(u,kv,last=True)
    else:
        run=GraphRuntime(model,b,n,32,variant)
        def pf():return run.prefill(prompt)
        dec=run.decode
    sync()
    setup_ms=now()-start
    init_peak=torch.cuda.max_memory_allocated()
    init_reserved=torch.cuda.max_memory_reserved()
    after=torch.cuda.memory_allocated()
    samples=[]
    for i in range(-2,9):
        sync()
        torch.cuda.reset_peak_memory_stats()
        start=now()
        z=pf()
        sync()
        prefill=now()-start
        pf_peak=torch.cuda.max_memory_allocated()
        assert z.shape==(b,1,50257) and z.isfinite().all()
        first=z.clone()
        del z
        allocated=torch.cuda.memory_allocated()-first.numel()*first.element_size()
        cap=run.kv_bytes if variant!='original' else kv.nbytes(ops)
        checksum=first.float().sum().item()
        del first
        sync()
        start=now()
        for u in steps:z=dec(u)
        sync()
        decode=(now()-start)/32
        peak=torch.cuda.max_memory_allocated()
        reserve=torch.cuda.max_memory_reserved()
        assert z.shape==(b,1,50257) and z.isfinite().all()
        if variant=='original':
            assert kv.length==n+32
            endbytes=kv.nbytes(ops)
        else:
            assert run.length==n+32==int(run.pos.item())
            endbytes=run.kv_bytes
        if i>=0:
            samples.append(dict(prefill_ms=prefill,decode_ms=decode,peak=max(init_peak,peak),
                replay_peak=peak,prefill_peak=pf_peak,reserved=max(init_reserved,reserve),
                first=checksum,last=z.float().sum().item(),after_prefill=allocated))
        del z
    assert app_count()==1
    assert len({(s['first'],s['last']) for s in samples})==1
    row=dict(arm=arm,seed=seed,variant=variant,batch=b,n=n,steps=32,base=base,after_setup=after,
        init_peak=init_peak,setup_ms=setup_ms,capacity=cap,end_capacity=endbytes,torch=str(torch.__version__),
        triton=triton.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),trials=samples)
    return row

def main(extra=False):
    setup()
    DEST.mkdir(exist_ok=True,parents=True)
    dims=SHAPES if not extra else [(1,8000),(4,4096)]
    for seed in (6205,6208):
        for b,n in dims:
            order=ARMS if seed==6205 else ARMS[::-1]
            for arm in order:
                todo=(VARS if (b,n)==(1,2048) else ['graph','parallel','hybrid'])
                todo=todo if seed==6205 else todo[::-1]
                model=None
                for variant in todo:
                    path=DEST/f'{arm}_{seed}_{variant}_{b}_{n}.json'
                    if path.exists():continue
                    if model is None:model=load(f'{arm}_{seed}').bfloat16()
                    row=bench(model,b,n,variant,seed,arm)
                    temp=path.with_suffix('.tmp')
                    temp.write_text(json.dumps(row,allow_nan=False))
                    temp.replace(path)
                    print(path.stem,*[round(statistics.median(t[k] for t in row['trials'])/(2**20 if k in ('peak','reserved') else 1),3)
                         for k in ('prefill_ms','decode_ms','peak','reserved')],flush=True)
                del model
if __name__=='__main__':main('extra' in sys.argv)
