"""Full vocabulary exactness, request reuse, greedy checks and paired timings."""
import sys,statistics
from scripts.v2_trial import *
from scripts.runtime_io import load
from scripts import deep_bench
from scripts.decode_graph import generate
from src.models.runtime_bf16 import BF16Runtime,TreeCache
from src.models.fast_runtime import pack_model,PackedRuntime
from src.models.deep_runtime import DeepRuntime
from src.models.prompt_reuse import PrefixRuntime

DIMS=((1,2048),(4,4096),(1,8000),(1,128),(1,512),(4,512),(4,2048))
NAMES=('T82','T84','GQA2')
def model(arm,seed):
    return load('gqa2_'+str(seed)).cpu() if arm=='GQA2' else load_trial(f'{arm}_{seed}')

def slot(p,b,n,s,mode):
    if mode=='compact':return PackedRuntime(p,b,n,s,mode)
    if mode=='prefix':return PrefixRuntime(p,b,n,s)
    return DeepRuntime(p,b,n,s,mode)

def modes(arm,b,n):
    if (b,n) in DIMS[3:]:return ['relay']
    return ['relay','compact']+(['prefix'] if arm=='T82' else [])

@torch.inference_mode()
def check(arm,seed,quick=False,*,D=D,model=model,modes=modes,pack_model=pack_model,slot=slot):
    dest=D/'checks'
    dest.mkdir(exist_ok=True)
    path=dest/f'{arm}_{seed}.json'
    if path.exists() and not quick:return
    weights=model(arm,seed).bfloat16()
    p=pack_model(weights).cuda()
    m=weights.cuda()
    x,_,_,lengths,_=evaluation_data('val',True)
    docs=x[lengths==512][:4]
    torch.manual_seed(911)
    rows=[]
    cases=[(1,480),(2,513),(4,4096)] if quick else [(1,480),(2,513)]+list(DIMS)
    for b,n in cases:
        s=32
        ref=BF16Runtime(m,n+s)
        samples=[]
        for j in range(4 if n==480 else 1):
            seq=docs[j:j+1] if n==480 else torch.randint(0,50257,(b,n+s),device='cuda')
            prompt=seq[:,:n].contiguous()
            steps=list(seq[:,n:].split(1,dim=1))
            cache=TreeCache(m.config)
            gold=torch.cat([ref(t,cache,last=True) for t in [prompt]+steps],dim=1)
            greedy=None
            if n==480:
                cache=TreeCache(m.config)
                tokens=[ref(prompt,cache,last=True).argmax(-1)]
                for _ in range(s-1):tokens.append(ref(tokens[-1],cache,last=True).argmax(-1))
                greedy=torch.cat(tokens,1)
            assert cache.nbytes(ops)==m.config.expected_cache(cache.length,b,2)
            samples.append((prompt,steps,gold,greedy))
        for mode in modes(arm,b,n):
            run=slot(p,b,n,s,mode)
            for j,(prompt,steps,gold,greedy) in enumerate(samples):
                def predict():
                    return torch.cat([run.prefill(prompt).clone()]+[run.decode(t).clone() for t in steps],1)
                z=predict()
                run.prefill(prompt.flip(1))
                run.decode(steps[0])
                z2=predict()
                diff=(z.float()-gold.float()).abs()
                row=dict(arm=arm,seed=seed,batch=b,length=n,mode=mode,doc=j,positions=b*33,
                    max_abs=float(diff.max()),mismatch=int((diff.amax(-1)!=0).sum()),
                    repeated=int((z!=z2).any(-1).sum()),greedy=0,changed=0,
                    capacity=run.kv_bytes,scratch=getattr(run,'slot_bytes',0))
                if greedy is not None:
                    row.update(greedy=s,changed=int((generate(run,prompt,s)!=greedy).sum()))
                assert torch.isfinite(z).all() and row['mismatch']==row['repeated']==row['changed']==0,row
                rows.append(row)
            print(arm,seed,b,n,mode,'OK',flush=True)
            del run
    if not quick:dump(path,rows)

@torch.inference_mode()
def measure(*,D=D,model=model,modes=modes,pack_model=pack_model,NAMES=NAMES,slot=slot,variants=('relay','compact','prefix')):
    dest=D/'times'
    dest.mkdir(exist_ok=True)
    # Let any co-located training job exit before timing. The bench harness also
    # verifies exclusive GPU use before and after each cell.
    torch.cuda.synchronize()  # Initialize this process before counting CUDA clients.
    for _ in range(180):
        if deep_bench.app_count()==1:break
        time.sleep(5)
    if deep_bench.app_count()!=1:raise RuntimeError('GPU still shared')
    deep_bench.slot=slot
    for arm in NAMES:
        for seed in SEEDS_V2:assert (D/'checks'/f'{arm}_{seed}.json').is_file()
    for i,seed in enumerate(SEEDS_V2):
        weights={a:model(a,seed).bfloat16() for a in NAMES}
        for b,n in DIMS:
            arms=list(NAMES[i:]+NAMES[:i])
            todo=[(a,m) for m in variants for a in arms if m in modes(a,b,n)]
            if i==1:todo.reverse()
            for a,m in todo:
                path=dest/f'{a}_{seed}_{m}_{b}_{n}.json'
                if path.exists():continue
                p=pack_model(weights[a]).cuda()
                row=deep_bench.bench(p,b,n,m,seed,a)
                del p
                dump(path,row)
                print(path.stem,statistics.median(t['decode_ms'] for t in row['trials']),flush=True)

if __name__=='__main__':
    setup_trial()
    if sys.argv[1]=='quick':check('T82',6202,True)
    elif sys.argv[1]=='check':
        for s in SEEDS_V2:
            for a in NAMES:check(a,s)
    elif sys.argv[1]=='measure':measure()
    else:raise ValueError(sys.argv[1])
