"""Boundary checks against the original BF16 implementation."""
import torch,json,sys
from scripts.deep_base import D,setup
from scripts.fast_io import load
from scripts.fast_check import DIMS
from src.models.runtime_bf16 import BF16Runtime,TreeCache
from src.models.fast_runtime import pack_model,PackedRuntime
from src.models.deep_runtime import DeepRuntime

ARMS=('treek8v4','gqa2')
MODES=('pool','tiles','split','solo','group')

def slot(p,b,n,s,mode):
    if mode=='compact':return PackedRuntime(p,b,n,s,mode)
    return DeepRuntime(p,b,n,s,mode)

@torch.inference_mode()
def main(relay=False):
    setup()
    D.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(77)
    quick='quick' in sys.argv
    rows=[]
    for arm in ARMS:
        m=load(arm+'_6203').bfloat16()
        p=pack_model(m).cuda()
        cases=[(2,73,9)] if quick else [(1,1,65),(2,31,37),(2,257,32),(1,73,65)]+[(b,n,32) for b,n in DIMS]
        for b,n,s in cases:
            x=torch.randint(0,50257,(b,n+s),device='cuda')
            line=[x[:,:n].contiguous()]+list(x[:,n:].split(1,dim=1))
            ref=BF16Runtime(m,n+s)
            cache=TreeCache(m.config)
            gold=torch.cat([ref(t,cache,last=True) for t in line],dim=1)
            for mode in (('relay',) if relay else MODES):
                run=slot(p,b,n,s,mode)
                def predict():
                    return torch.cat([run.prefill(line[0]).clone()]+[run.decode(t).clone() for t in line[1:]],dim=1)
                z=predict()
                run.prefill(line[0].flip(1))
                assert torch.equal(predict(),z) and run.length==int(run.pos.item())==n+s
                try:run.decode(line[-1])
                except ValueError:pass
                else:raise AssertionError('capacity')
                diff=(z.float()-gold.float()).abs()
                row=dict(arm=arm,mode=mode,batch=b,n=n,steps=s,positions=b*(s+1),max_abs=diff.max().item(),
                         bad=int((diff.amax(-1)>0).sum()),changed=int((z.argmax(-1)!=gold.argmax(-1)).sum()))
                print(arm,b,n,mode,row['max_abs'],row['bad'],row['changed'],flush=True)
                assert torch.isfinite(z).all() and (mode=='split' or row['max_abs']==0)
                rows.append(row)
                del run,z
        del m,p
    if not quick:(D/('relay_checks.json' if relay else 'checks.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
