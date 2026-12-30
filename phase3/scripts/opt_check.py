"""Compare against the frozen BF16 runtime at every generated step."""
import torch,sys,json,gc,time
from scripts.runtime_io import setup,load,D
from src.models.runtime_bf16 import BF16Runtime,TreeCache
from src.models.graph_runtime import GraphRuntime
dest=D.parent/'gpu_3b_opt'
@torch.inference_mode()
def test(m,b,n,steps,variants):
    device=m.weights['emb'].device
    ref=BF16Runtime(m,n+steps)
    x=torch.randint(0,m.config.vocab,(b,n+steps),device=device)
    kv=TreeCache(m.config)
    prompt=x[:,:n].contiguous()
    parts=[prompt]+list(x[:,n:].split(1,1))
    target=torch.cat([ref(a,kv,last=True) for a in parts],1)
    rows=[]
    for variant in variants:
        r=GraphRuntime(m,b,n,steps,variant)
        def sequence():
            return torch.cat([r.prefill(prompt).clone()]+[r.decode(a).clone() for a in parts[1:]],1)
        z=sequence()
        assert int(r.pos.item())==n+steps
        try:r.decode(parts[-1])
        except ValueError:pass
        else:raise AssertionError('capacity')
        if variant in ('graph','parallel','hybrid'):
            r.prefill(prompt.flip(1))
            assert torch.equal(z,sequence()),'stale data'
        delta=(z.float()-target.float()).abs()
        row=dict(batch=b,length=n,steps=steps,variant=variant,max_abs=delta.max().item(),
                 rel_l2=(delta.norm()/target.float().norm()).item(),
                 changed=int((z.argmax(-1)!=target.argmax(-1)).sum()),bad_positions=int((delta.amax(-1)>0).sum()))
        print(row,flush=True)
        rows.append(row)
        del r
    return rows

if __name__=='__main__':
    setup()
    torch.manual_seed(395)
    for a in ('treek12v4','gqa2'):
        m=load(f'{a}_6208').bfloat16()
        rows=[]
        for b,n,s in [(1,512,32),(4,2048,32),(1,1,64),(1,31,35),(1,73,65),
                      (2,257,32),(1,2048,32),(1,128,32),(4,512,32),(4,4096,32),(1,8000,32)]:
            variants=['graph','parallel','hybrid'] if n>=4096 else ['prealloc','fused','graph','parallel','hybrid']
            rows+=test(m,b,n,s,variants)
        dest.mkdir(exist_ok=True,parents=True)
        (dest/f'final_{a}.json').write_text(json.dumps(rows,indent=2))
        assert all(row['max_abs']==0. for row in rows)
        print(a,'done',flush=True)
