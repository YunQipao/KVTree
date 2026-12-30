"""Every logit must match the frozen reference, including after slot reuse."""
import sys,json,torch
from scripts.fast_io import setup,load,D,ARMS
from src.models.runtime_bf16 import BF16Runtime,TreeCache
from src.models.graph_runtime import GraphRuntime
from src.models.fast_runtime import PackedRuntime,pack_model
MODES=('hybrid','packed','ordered','arena','compact')
DIMS=((1,2048),(1,128),(1,512),(4,512),(4,2048),(1,8000),(4,4096))

@torch.inference_mode()
def check(m,p,b,n,s):
    x=torch.randint(0,50257,(b,n+s),device='cuda')
    parts=[x[:,:n].contiguous()]+list(x[:,n:].split(1,1))
    ref=BF16Runtime(m,n+s)
    cache=TreeCache(m.config)
    target=torch.cat([ref(part,cache,last=True) for part in parts],1)
    rows=[]
    for mode in MODES:
        slot=GraphRuntime(m,b,n,s,mode) if mode=='hybrid' else PackedRuntime(p,b,n,s,mode)
        def run():
            return torch.cat([slot.prefill(parts[0]).clone()]+[slot.decode(u).clone() for u in parts[1:]],1)
        z=run()
        slot.prefill(parts[0].flip(1))
        assert torch.equal(run(),z) and int(slot.pos.item())==n+s
        try:slot.decode(parts[-1])
        except ValueError:pass
        else:raise AssertionError('capacity guard')
        delta=(z.float()-target.float()).abs()
        rec=dict(batch=b,length=n,steps=s,mode=mode,max_abs=float(delta.max()),
                 changed=int((z.argmax(-1)!=target.argmax(-1)).sum()),positions=b*(s+1),
                 bad=int((delta.amax(-1)>0).sum()))
        print(b,n,mode,rec['max_abs'],rec['changed'],rec['bad'],flush=True)
        rows.append(rec)
        assert rec['max_abs']==0.,rec
        del slot
    return rows

@torch.inference_mode()
def main():
    setup()
    D.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(63)
    for arm in ARMS:
        print(arm,flush=True)
        m=load(arm+'_6203').bfloat16()
        p=pack_model(m).cuda()
        rows=[]
        cases=[(1,73,9)] if 'quick' in sys.argv else [(1,73,65),(1,1,64),(2,31,37),(2,257,32)]+[(b,n,32) for b,n in DIMS]
        for b,n,s in cases:rows+=check(m,p,b,n,s)
        if 'quick' not in sys.argv:(D/(arm+'_checks.json')).write_text(json.dumps(rows))
        del p,m
if __name__=='__main__':main()
