"""BF16 consistency, including validation drift and long synthetic prompts."""
import json,sys,time
import torch
from torch.nn import functional as F
from src.models.native_tree import TreeCache,ops
from src.models.runtime_bf16 import BF16Runtime
from scripts.runtime_io import setup,load,SPECS,evaluation_data,D

def diff(x,y):
    delta=x.float()-y.float()
    mx=delta.abs().max().item()
    rel=(delta.norm()/y.float().norm().clamp_min(1e-30)).item()
    assert torch.isfinite(delta).all()
    return dict(max_abs=mx,rel_l2=rel,top1=int((x.argmax(-1)!=y.argmax(-1)).sum()),
                passed=mx<=.02 and rel<=.012)

def check(m,x,chunks,case,tail=0):
    c=m.config
    b,n=x.shape
    def pick(a):return a[:,-tail:] if tail else a
    full=m(x)
    altered=x.clone()
    altered[:,n//2:]=(altered[:,n//2:]+3)%c.vocab
    assert torch.equal(m(altered)[:,:n//2],full[:,:n//2])
    if isinstance(m,BF16Runtime):assert torch.equal(m(x,last=True),full[:,-1:])
    target=pick(full)
    for chunk in chunks:
        results={}
        for mode in ('compact','materialized'):
            kv=TreeCache(c,mode)
            if tail:
                m(x[:,:-tail],kv,last=True)
                pieces=x[:,-tail:].split(chunk,dim=1)
            else:pieces=x.split(chunk,dim=1)
            results[mode]=torch.cat([m(u,kv) for u in pieces],1)
            assert kv.length==n and kv.nbytes(ops)==c.expected_cache(n,b,2,mode)
        a,d=results.values()
        yield dict(case=case,batch=b,n=n,chunk=chunk,positions=b*(tail or n),
                   compact_full=diff(a,target),materialized_full=diff(d,target),same=diff(a,d))

def against(m,x,y):
    out=[]
    for lo in range(0,len(x),4):
        z=m(x[lo:lo+4])
        labels=y[lo:lo+4]
        loss=F.cross_entropy(z.float().flatten(0,1),labels.flatten(),reduction='sum')
        out.append((loss.item(),z.argmax(-1)[labels!=-100].cpu()))
    return sum(t for t,_ in out)/int((y!=-100).sum()),torch.cat([a for _,a in out])

@torch.inference_mode()
def main():
    setup()
    dest=D/'audit'
    dest.mkdir(exist_ok=True,parents=True)
    x,y,_,lengths,_=evaluation_data('val',True)
    short=x[:1,:73]
    docs=x[lengths==512]
    assert len(docs)>=4 and lengths[0]>=73
    ids=torch.randint(0,50257,(4,2080),device='cuda',generator=torch.Generator(device='cuda').manual_seed(207))
    for seed in (6208,6205,6202,6203,6204,6206,6207,6209):
        for name in SPECS:
            tag=f'{name}_{seed}'
            fp=dest/(tag+'.json')
            if fp.exists():continue
            start=time.time()
            m=load(tag)
            ref=m(short)
            if seed==6205:loss,top=against(m,x,y)
            m.bfloat16()
            native=m(short)
            r=BF16Runtime(m)
            result=dict(seed=seed,arm=SPECS[name][0],legacy_fp32=diff(native,ref),
                        fixed_fp32=diff(r(short),ref),checks=list(check(r,short,(1,7,73),'original')))
            if seed==6208 and name=='treek12v4':
                result['original_replay']=list(check(m,short,(1,7,73),'original'))
            if seed==6205:
                fixed,candidates=against(r,x,y)
                old,baseline=against(m,x,y)
                result['mini']=dict(fp32=loss,bf16=old,fixed=fixed,positions=len(top),
                                    changed_fixed=int((top!=candidates).sum()),changed_old=int((top!=baseline).sum()))
                result['checks']+=list(check(r,docs[:1],(1,7,31,32,33,127,512),'validation'))
                result['checks']+=list(check(r,docs[1:3,:257],(7,32,65),'batch'))
                result['checks']+=list(check(r,ids[:1],(1,7,32),'long',32))
                # Last-token check at batch four, including the generation boundary.
                kv=TreeCache(m.config)
                r(ids[:,:2048],kv,last=True)
                for piece in ids[:,2048:].split(1,1):last=r(piece,kv,last=True)
                result['batch4']=diff(last,r(ids,last=True))
                assert kv.nbytes(ops)==m.config.expected_cache(2080,4,2)
            mx=max(a[k]['max_abs'] for a in result['checks'] for k in ('same','compact_full','materialized_full'))
            tmp=fp.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(fp)
            print(tag,round(time.time()-start,2),'max',mx,'mini',result.get('mini'),flush=True)
            del m,r
if __name__=='__main__':main()
