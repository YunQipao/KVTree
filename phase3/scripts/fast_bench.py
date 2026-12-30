"""Synchronized full-vocabulary prefill and 32 decode updates. One GPU process."""
import gc,json,random,statistics,subprocess,sys,time
import torch,triton
from src.models.graph_runtime import GraphRuntime
from src.models.fast_runtime import PackedRuntime,pack_model
from scripts.fast_io import setup,load,D,ARMS,SEEDS
from scripts.fast_check import MODES,DIMS
from scripts.runtime_bench import app_count

DEST=D/'times'
def prepare_model(m,mode):
    return (m if mode=='hybrid' else pack_model(m)).cuda()

def create(m,b,n,mode):
    cls=GraphRuntime if mode=='hybrid' else PackedRuntime
    return cls(m,b,n,32,mode)

def now():return time.perf_counter_ns()*1e-6
def sync():torch.cuda.synchronize()
@torch.inference_mode()
def bench(model,b,n,variant,seed,arm,warmups=2,repeats=9):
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
    run=create(model,b,n,variant)
    def pf():return run.prefill(prompt)
    dec=run.decode
    sync()
    setup_ms=now()-start
    init_peak=torch.cuda.max_memory_allocated()
    init_reserved=torch.cuda.max_memory_reserved()
    after=torch.cuda.memory_allocated()
    samples=[]
    for i in range(-warmups,repeats):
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
        cap=run.kv_bytes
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
        init_peak=init_peak,setup_ms=setup_ms,arena_bytes=run.arena.numel()*2 if getattr(run,'arena',None) is not None else 0,capacity=cap,end_capacity=endbytes,torch=str(torch.__version__),
        triton=triton.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),trials=samples)
    return row

@torch.inference_mode()
def main():
    setup()
    DEST.mkdir(exist_ok=True,parents=True)
    for idx,seed in enumerate(SEEDS):
        for b,n in DIMS:
            for arm in ARMS[idx:]+ARMS[:idx]:
                modes=MODES if (b,n)==(1,2048) else ('hybrid','arena','compact')
                if (idx+ARMS.index(arm))%2:modes=modes[::-1]
                todo=[(mode,DEST/f'{arm}_{seed}_{mode}_{b}_{n}.json') for mode in modes]
                if all(path.exists() for _,path in todo):continue
                weights=load(f'{arm}_{seed}').cpu().bfloat16()
                for mode,path in todo:
                    if path.exists():continue
                    # Module.cuda() moves the module in-place. Return it to host
                    # before preparing a packed copy so only one model is resident.
                    model=prepare_model(weights,mode)
                    row=bench(model,b,n,mode,seed,arm)
                    model.cpu()
                    del model
                    temp=path.with_suffix('.tmp')
                    temp.write_text(json.dumps(row,allow_nan=False))
                    temp.replace(path)
                    print(path.stem,*[round(statistics.median(t[k] for t in row['trials'])/(2**20 if k in ('peak','reserved') else 1),4)
                         for k in ('prefill_ms','decode_ms','peak','reserved')],flush=True)
                del weights
if __name__=='__main__':main()
