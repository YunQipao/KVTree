"""Small forward, gradient, causal and KV cache checks on CUDA."""
from scripts.study import *
from scripts.evaluate import check
def main():
    setup(check_data=False)
    from dataclasses import replace
    torch.manual_seed(735)
    x=torch.randint(0,157,(2,73),device='cuda')
    for name in METHODS:
        c=replace(config(name),vocab=157,width=160,ff=224)
        m=model_for(c,6205).double().cuda()
        for row in check(m,x,'random',(1,7,73)):
            assert all(row[k]['passed'] for k in ('same','materialized_full','compact_full')),row
        out=m(x)
        out.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0 for p in m.parameters())
        if name=='cla2':
            assert c.parents==(-1,0,-1,2,-1,4,-1,6) and c.window==32
            # In the local-only region CLA must match the same per-layer GQA weights.
            local=model_for(replace(c,method='gqa',window=0),6205).double().cuda()
            local.load_state_dict(m.state_dict())
            assert torch.allclose(local(x)[:,:32],out[:,:32],atol=1e-10,rtol=1e-10)
            assert (local(x)[:,32:]-out[:,32:]).abs().max()>.001
        if name=='mqa':
            # Duplicating the KV head makes two-head GQA reduce to MQA.
            twin=model_for(replace(c,kv_heads=2),6205).double().cuda()
            with torch.no_grad():
                for key,p in twin.weights.items():
                    z=m.weights[key]
                    p.copy_(z.repeat(1,2) if p.shape!=z.shape else z)
            assert torch.allclose(twin(x),out,atol=1e-10,rtol=1e-10)
        print('small control OK',name,config(name).expected_cache(2048,1,2))

if __name__=='__main__':main()
