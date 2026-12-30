"""Independent tensor-level checks against explicit FP32 references."""
import torch
from src.models.runtime_bf16 import BF16Runtime, attention, mm, norm, TreeCache
from src.models.native_tree import NativeTreeLM, TreeConfig, ops
from src.models.native_tree_kv import KVTreeLM, KVConfig

@torch.inference_mode()
def main():
    torch.manual_seed(301)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def rand(*shape):
        return torch.randn(shape,dtype=torch.bfloat16,device='cuda')
    def close(z,ref):
        delta=z.float()-ref
        err=(delta.norm()/ref.norm()).item()
        assert torch.isfinite(z).all() and err<.006,err
        return err
    errors=[]
    for t in (1,17,63,64,65,129):
        for n in (1,2,5):
            for prefix in (0,31,128):
                s=prefix+t
                q=rand(2,10,t,32)
                k,v=rand(2,n,s,32),rand(2,n,s,32)
                d=torch.arange(prefix,s,device='cuda')[:,None]-torch.arange(s,device='cuda')
                for window in (0,32):
                    local=None
                    mask=d>=0
                    if window:
                        l=min(s,31+t)
                        local=(rand(2,n,l,32),rand(2,n,l,32))
                        kk,vv=(torch.cat((a,b),2) for a,b in zip((k,v),local))
                        mask=torch.cat((d>=32, (d[:,-l:]>=0)&(d[:,-l:]<32)),1)
                    else:kk,vv=k,v
                    key,value=(a.float().repeat_interleave(10//n,dim=1) for a in (kk,vv))
                    weights=(q.float()@key.transpose(-1,-2))*32**-.5
                    ref=weights.masked_fill(~mask,-torch.inf).softmax(-1)@value
                    errors.append(close(attention(q,k,v,local),ref))
    print('attention',len(errors),max(errors))
    errors=[]
    for k in (4,8,12):
        u,w=rand(2,5,73,k),rand(5,k,32)
        errors.append(close(mm(u,w),u.float()@w.float()))
    x,g=rand(2,73,320),rand(320)
    errors.append(close(norm(x,g),x.float()*torch.rsqrt(x.float().square().mean(-1,True)+1e-5)*g.float()))
    for w in (rand(320,320),rand(320,1024),rand(50257,320).T):
        errors.append(close(mm(x,w),x.float()@w.float()))
    print('linear and norm',len(errors),max(errors))
    ids=torch.randint(0,257,(2,99),device='cuda')
    for method in ('gqa','cla','tree','residual','star','custom'):
        args=dict(method=method,width=320,vocab=257,layers=8,heads=10,kv_heads=5,delta=12,ff=1024,
                  window=0 if method=='gqa' else 32,custom_parents=(-1,0,0,0,1,2,3,3) if method=='custom' else ())
        model=(KVTreeLM(KVConfig(**args,value_rank=4)) if method in ('tree','residual') else
               NativeTreeLM(TreeConfig(**args))).eval().cuda().bfloat16()
        r=BF16Runtime(model,capacity=99)
        expected=r(ids)
        for mode in ('compact','materialized'):
            cache=TreeCache(r.config,mode)
            actual=torch.cat([r(s,cache) for s in ids.split([3,29,31,1,35],1)],1)
            assert torch.equal(expected,actual) and torch.equal(actual[:,-1:],r(ids,last=True))
            assert cache.nbytes(ops)==r.config.expected_cache(99,2,2,mode)
            try:r(ids[:,:1],cache)
            except ValueError:pass
            else:raise AssertionError('capacity')
        print(method,'ok')
if __name__=='__main__':main()
