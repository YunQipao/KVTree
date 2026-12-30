"""Frozen endpoint scoring. Evaluate complete documents, independent 512-token windows."""
from scripts.v2_trial import *
import scripts.v2_data as data

@torch.inference_mode()
def score(m,sample,batch=8,*,adaptive=False):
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
        z=m(x,static) if adaptive else split_forward(m.config,m.weights,static,x)
        assert z.dtype==torch.float32
        raw=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none')
        results.append(raw.reshape_as(y).double().sum(1))
        del z,raw
    sums=np.bincount(keys[order],weights=torch.cat(results).cpu().numpy(),minlength=len(lens))
    assert np.isfinite(sums).all() and (sums>0).all()
    return dict(documents=len(lens),tokens=int(lens.sum()),ids=hashes,targets=lens.tolist(),
                loss_sums=sums.tolist(),nll=float(sums.sum()/lens.sum()))

def main():
    setup_trial()
    for tag in RUNS:
        assert (D/'runs'/(tag+'.json')).is_file()
        assert (WEIGHTS/(tag+'_final.pt')).is_file()
    for s in SEEDS_V2:
        r=[json.loads((D/'runs'/f'{a}_{s}.json').read_text()) for a in ARMS]
        assert len({x['meta']['common'] for x in r})==1
        assert r[0]['meta']['init']==r[3]['meta']['init']
    data.enable_eval(WEIGHTS,RUNS)
    sets={k:evaluation_data(k) for k in ('val','test')}
    assert int(sets['val'][3].sum())==988587 and int(sets['test'][3].sum())==1012718
    for tag in RUNS:
        dst=D/'eval'/(tag+'.json')
        if dst.exists():continue
        m=load_trial(tag).cuda()
        result={k:score(m,sample) for k,sample in sets.items()}
        result.update(tag=tag,digest=sha(WEIGHTS/(tag+'_final.pt')))
        dump(dst,result)
        print(tag,*(round(result[k]['nll'],7) for k in sets),flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':main()
