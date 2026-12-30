"""Exercise identical inputs across different prefix requests, including poisoned buffers."""
from scripts.v2_runtime import *

@torch.inference_mode()
def run(seed,n,b,mode,rounds):
    weights=model('T82',seed).bfloat16()
    p=pack_model(weights).cuda()
    m=weights.cuda()
    torch.manual_seed(911)
    for shape in [(2,513)]+list(DIMS):
        x=torch.randint(0,50257,(shape[0],shape[1]+32),device='cuda')
        if (b,n)==shape:break
    assert x.shape==(b,n+32)
    prompt=x[:,:n].contiguous()
    steps=list(x[:,n:].split(1,dim=1))
    ref=BF16Runtime(m,n+32)
    cache=TreeCache(m.config)
    gold=torch.cat([ref(t,cache,last=True) for t in [prompt]+steps],dim=1)
    slot1=slot(p,b,n,32,mode)
    rows=[]
    prior=None
    for j in range(rounds):
        slot1.prefill(prompt.flip(1) if j%2==0 else prompt.roll(j+1,1))
        slot1.decode(steps[0])
        if j%3==2:
            for buf in (slot1.arena,slot1.residual,*slot1.local,*slot1.global_kv,*slot1.delta):
                buf.fill_(float('nan'))
        z=torch.cat([slot1.prefill(prompt).clone()]+[slot1.decode(t).clone() for t in steps],dim=1)
        bank=[a for pair in getattr(slot1,'banks',{}).values() for a in pair]
        state=[*slot1.global_kv,*slot1.delta,*slot1.local,*bank]
        if prior is None:prior=[a.clone() for a in state]
        err=(z.float()-gold.float()).abs()
        row=dict(seed=seed,mode=mode,length=n,batch=b,trial=j,positions=b*33,
            mismatch=int((z!=gold).any(-1).sum()),max_abs=float(err.max()),
            state_diff=[int((u!=v).sum()) for u,v in zip(state,prior)])
        rows.append(row)
        if row['mismatch']:print(row,(z!=gold).any(-1).nonzero()[:10].tolist(),flush=True)
    print(seed,mode,b,n,rounds,'failed',sum(r['mismatch']>0 for r in rows),flush=True)
    return rows

if __name__=='__main__':
    setup_trial()
    if 'probe' in sys.argv:
        for mode in ('prefix','relay'):run(6203,8000,1,mode,20)
    else:
        rows=[]
        for s in SEEDS_V2:
            for b,n in ((1,8000),(4,4096)):
                rows.extend(run(s,n,b,'prefix',12))
        dump(D/'stress.json',rows)
