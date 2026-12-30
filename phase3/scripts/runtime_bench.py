"""Single GPU, synchronized, closed-loop microbenchmark of fixed inputs.

Use one process on an otherwise idle GPU. Each decode input is fixed, without
sampling or host tokenization. All paths return one full vocabulary vector.
"""
import json, os, time, random, subprocess, gc, sys
from pathlib import Path
import torch
import triton
from src.models.native_tree import TreeCache,ops,TorchOps,forward
from src.models.native_tree_kv import KVConfig,forward as asym
from src.models.runtime_bf16 import BF16Runtime
from scripts.runtime_io import setup,load,SPECS,D

class LastHead:
    def __init__(self,w):self.w=w
    def __rmatmul__(self,x):return x[:,-1:]@self.w

class LastOps(TorchOps):
    @staticmethod
    def transpose(x,axes):
        y=x.permute(*axes)
        return LastHead(y) if y.ndim==2 else y

class Legacy:
    def __init__(self,m):
        self.m=m
        self.config=m.config
        self.call=asym if isinstance(m.config,KVConfig) else forward
        self.ops=LastOps()
    def __call__(self,x,kv,last):
        assert last
        return self.call(self.config,self.m.weights,self.ops,x,kv)

def app_count():
    args=['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']
    return len(subprocess.check_output(args,text=True).splitlines())

def single(run,mode,prompt,steps):
    c=run.config
    b,n=prompt.shape
    kv=TreeCache(c,mode)
    torch.cuda.synchronize()
    baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    z=run(prompt,kv,last=True)
    torch.cuda.synchronize()
    fill=(time.perf_counter_ns()-start)*1e-6
    pf_peak=torch.cuda.max_memory_allocated()
    assert z.shape==(b,1,c.vocab) and z.isfinite().all()
    del z
    stored=kv.nbytes(ops)
    assert stored==c.expected_cache(n,b,2,mode)
    after=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    for u in steps:z=run(u,kv,last=True)
    torch.cuda.synchronize()
    decode=(time.perf_counter_ns()-start)*1e-6/len(steps)
    gen_peak=torch.cuda.max_memory_allocated()
    assert z.shape==(b,1,c.vocab) and z.isfinite().all()
    assert kv.length==n+len(steps) and kv.nbytes(ops)==c.expected_cache(kv.length,b,2,mode)
    return dict(prefill_ms=fill,decode_ms=decode,cache_bytes=stored,base=baseline,
                after_prefill=after,prefill_peak=pf_peak,decode_peak=gen_peak,
                peak=max(pf_peak,gen_peak),last=float(z.float().sum()))

@torch.inference_mode()
def measure(name,seed,engine,cases,dest):
    tag=f'{name}_{seed}'
    m=load(tag).bfloat16()
    runtime=BF16Runtime(m) if engine=='fixed' else Legacy(m)
    for mode,b,n in cases:
        path=dest/f'{tag}_{engine}_{mode}_{b}_{n}.json'
        if path.exists():continue
        assert app_count()==1,'contention'
        torch.cuda.empty_cache()
        x=torch.randint(0,50257,(b,n+32),generator=torch.Generator().manual_seed(19+b+n)).cuda()
        prompt=x[:,:n].contiguous()
        steps=list(x[:,n:].split(1,dim=1))
        trials=[]
        for r in range(-2,9):
            row=single(runtime,mode,prompt,steps)
            if r>=0:trials.append(row)
        assert app_count()==1,'contention'
        assert len({q['last'] for q in trials})==1
        result=dict(arm=SPECS[name][0],seed=seed,batch=b,length=n,steps=32,mode=mode,
                    engine=engine,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    cuda=torch.version.cuda,triton=triton.__version__,trials=trials)
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(result,allow_nan=False))
        temp.replace(path)
        print(path.stem,round(row['prefill_ms'],3),round(row['decode_ms'],3),row['peak'],flush=True)
        del x,prompt,steps

def main():
    setup()
    dest=D/'timings'
    dest.mkdir(parents=True,exist_ok=True)
    dims=[(1,128),(1,512),(1,2048),(4,512),(4,2048)]
    order=list(SPECS)
    random.Random(207).shuffle(order)
    for seed in (6205,6208):
        for i,name in enumerate(order):
            cases=[('compact',b,n) for b,n in dims]
            if name=='treek12v4':cases.extend(('materialized',b,n) for b,n in dims)
            random.Random(seed+i).shuffle(cases)
            measure(name,seed,'fixed',cases,dest)
            gc.collect()
        order.reverse()
    for name in ('treek12v4','residualk8v4','gqa2','cla2','mqa'):
        measure(name,6205,'legacy',[('compact',1,n) for n in (512,2048)],dest)
        gc.collect()
if __name__=='__main__':main()
