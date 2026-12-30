"""Paired validation prompts, teacher-forced logits and greedy output."""
import torch,json
from scripts.deep_check import D,setup,slot,load,pack_model,ARMS,MODES,BF16Runtime,TreeCache
from scripts.fast_io import SEEDS,evaluation_data
from scripts.decode_graph import generate
from scripts.decode_bf16 import generate as reference

@torch.inference_mode()
def main(relay=False):
    setup()
    x,_,_,lengths,_=evaluation_data('val',True)
    x=x[lengths==512][:4]
    assert x.shape==(4,512)
    rows=[]
    for arm in ARMS:
        for seed in SEEDS:
            m=load(f'{arm}_{seed}').bfloat16()
            p=pack_model(m).cuda()
            ref=BF16Runtime(m,512)
            samples=[]
            for j in range(4):
                prompt=x[j:j+1,:480].contiguous()
                seq=[prompt]+list(x[j:j+1,480:].split(1,1))
                cache=TreeCache(m.config)
                gold=torch.cat([ref(u,cache,last=True) for u in seq],1)
                greedy=reference(m,prompt[0].tolist(),32)
                samples.append((seq,gold,greedy))
            for mode in (('relay',) if relay else MODES):
                run=slot(p,1,480,32,mode)
                for j,(seq,gold,greedy) in enumerate(samples):
                    z=torch.cat([run.prefill(seq[0]).clone()]+[run.decode(u).clone() for u in seq[1:]],1)
                    ids=generate(run,seq[0],32)[0].tolist()
                    assert len(ids)==len(greedy)==32 and z.isfinite().all()
                    diff=(z.float()-gold.float()).abs()
                    record=dict(arm=arm,seed=seed,doc=j,mode=mode,positions=33,
                        max_abs=float(diff.max()),bad=int((diff.amax(-1)>0).sum()),
                        changed=int((z.argmax(-1)!=gold.argmax(-1)).sum()),
                        greedy_diff=sum(a!=b for a,b in zip(ids,greedy)),greedy_tokens=32)
                    if mode!='split':assert record['max_abs']==record['greedy_diff']==0,record
                    rows.append(record)
                print(arm,seed,mode,rows[-1]['max_abs'],flush=True)
                del run
            del m,p,ref
    (D/('relay_validation.json' if relay else 'validation.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
