"""Matched FP32 scoring and separate cache diagnostics."""
from scripts.study import *
LIMITS={torch.float64:(1e-9,1e-9),torch.float32:(5e-5,1e-5),
        torch.float16:(.02,.012),torch.bfloat16:(.02,.012)}

def diff(pred,ref,dtype):
    a,b=LIMITS[dtype]
    delta=pred.double()-ref.double()
    err=delta.abs().max().item()
    rel=(delta.norm()/ref.double().norm().clamp_min(1e-30)).item()
    return dict(max_abs=err,rel_l2=rel,passed=err<=a and rel<=b)

@torch.inference_mode()
def check(model,ids,source,chunks,causal=True):
    c=model.config
    dt=next(model.parameters()).dtype
    ref=model(ids)
    n=ids.shape[1]
    extra={}
    if causal:
        changed=ids.clone()
        changed[:,n//2:]=(changed[:,n//2:]+3)%c.vocab
        extra['causal_max_abs']=(model(changed)[:,:n//2]-ref[:,:n//2]).abs().max().item()
        assert extra['causal_max_abs']==0
    for chunk in chunks:
        results={}
        sizes={}
        for mode in ('materialized','compact'):
            cache=TreeCache(c,mode)
            results[mode]=torch.cat([model(s,cache) for s in ids.split(chunk,1)],dim=1)
            sizes[mode]=cache.nbytes(ops)
            assert sizes[mode]==c.expected_cache(n,len(ids),next(model.parameters()).element_size(),mode)
        yield dict(method=c.method,window=c.window,source=source,dtype=str(dt),chunk=chunk,
                   length=n,batch=len(ids),bytes=sizes,**extra,
                   same=diff(results['compact'],results['materialized'],dt),
                   materialized_full=diff(results['materialized'],ref,dt),
                   compact_full=diff(results['compact'],ref,dt))

@torch.inference_mode()
def score(m,sample,batch=8):
    # Group only by padded length, without changing document context or labels.
    xs,ys,keys,lens,hashes=sample
    ns=(ys!=-100).sum(1).cpu().numpy()
    order=np.argsort(ns,kind='stable')
    results=[]
    static=StaticOps()
    for start in range(0,len(order),batch):
        idx=order[start:start+batch]
        length=64*math.ceil(int(ns[idx[-1]])/64)
        ii=torch.as_tensor(idx,device='cuda')
        x=xs.index_select(0,ii)[:,:length].contiguous()
        y=ys.index_select(0,ii)[:,:length].contiguous()
        z=forward(m.config,m.weights,static,x)
        assert z.dtype==torch.float32
        raw=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none')
        results.append(raw.reshape_as(y).double().sum(1))
        del z,raw
    vals=torch.cat(results).cpu().numpy()
    sums=np.bincount(keys[order],weights=vals,minlength=len(lens))
    assert np.isfinite(sums).all() and (sums>0).all()
    return dict(documents=len(lens),tokens=int(lens.sum()),ids=hashes,targets=lens.tolist(),
                loss_sums=sums.tolist(),nll=float(sums.sum()/lens.sum()))

def controls(m,mini):
    a=evaluate(m,mini)
    b=score(m,mini)
    largest=np.max(np.abs((np.array(a['loss_sums'])-b['loss_sums'])/a['targets']))
    assert largest<1e-4,largest
    out=dict(original=a['nll'],shuffled=evaluate(m,mini,shuffle=True)['nll'],
             batch_check_max_doc_error=float(largest),tokens=a['tokens'])
    if m.config.method not in ('gqa','cla'):
        save={}
        with torch.no_grad():
            for key,p in m.weights.items():
                if key.endswith(('_dk','_dv')):
                    save[key]=p.clone()
                    p.zero_()
            assert len(save)==14
            out['zero_delta']=evaluate(m,mini)['nll']
            for k,p in save.items():m.weights[k].copy_(p)
    return out

@torch.inference_mode()
def cache_diagnostics(m,mini):
    c=m.config
    seq=torch.arange(2048,device='cuda')[None,:]%c.vocab
    audit=[]
    storage={}
    for dt in (torch.float32,torch.bfloat16):
        m.to(dtype=dt)
        kv=TreeCache(c,'compact')
        m(seq,kv)
        num=kv.nbytes(ops)
        assert kv.length==2048 and num==c.expected_cache(2048,1,torch.empty((),dtype=dt).element_size())
        storage[str(dt)]=num
        del kv
        audit.extend(check(m,mini[0][:1,:73],'val_first73',(1,7,73)))
    return dict(bytes_2048=storage,audit=audit)


def main():
    setup()
    dest=OUT/'evaluation'
    dest.mkdir(exist_ok=True)
    mini=evaluation_data('val',True)
    arrays=dict(val=evaluation_data('val'),test=evaluation_data('test'),fresh=new_sample(),unseen=unseen())
    assert len(set().union(*(set(q[-1]) for q in arrays.values())))==sum(len(q[-1]) for q in arrays.values())
    for tag in TAGS:
        path=CK/(tag+'_final.pt')
        f=dest/(tag+'.json')
        if f.exists():
            assert json.loads(f.read_text())['sha256']==sha(path)
            continue
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['step']==STEPS and state['token_cursor']==TOTAL
        n,seed=tag.split('_')
        m=model_for(config(n),int(seed))
        assert state['record']['meta']['run']==tag and state['record']['meta']['config']==asdict(m.config)
        m.load_state_dict(state['model'])
        m.cuda().eval()
        control=controls(m,mini)
        assert abs(control['original']-state['record']['history'][-1]['val'])<1e-6
        del state
        data={name:score(m,sample) for name,sample in arrays.items()}
        diagnostics=cache_diagnostics(m,mini)
        dump(f,dict(tag=tag,sha256=sha(path),controls=control,**diagnostics,**data))
        print(tag,data['test']['nll'],flush=True)
        del m
if __name__=='__main__':main()
