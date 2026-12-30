"""Paired replay on validation inputs for the two shared workspace paths, across all seeds."""
import json,torch,sys
from scripts.fast_io import load,setup,D,evaluation_data,ARMS,SEEDS
from scripts.decode_bf16 import generate as previous
from scripts.decode_graph import generate
from src.models.fast_runtime import PackedRuntime,pack_model
from src.models.runtime_bf16 import BF16Runtime,TreeCache

@torch.inference_mode()
def main():
    setup()
    mode='compact' if 'compact' in sys.argv else 'arena'
    x,_,_,lengths,_=evaluation_data('val',True)
    x=x[lengths==512][:2]
    assert x.shape==(2,512)
    rows=[]
    for seed in SEEDS:
        for name in ARMS:
            m=load(f'{name}_{seed}').bfloat16()
            old=BF16Runtime(m,512)
            slot=PackedRuntime(pack_model(m).cuda(),1,480,32,mode)
            for j in range(2):
                prompt=x[j:j+1,:480].contiguous()
                cache=TreeCache(m.config)
                errors=[]
                for i,part in enumerate([prompt]+list(x[j:j+1,480:].split(1,1))):
                    reference=old(part,cache,last=True)
                    prediction=slot.decode(part) if i else slot.prefill(part)
                    errors.append((reference-prediction).abs().amax())
                greedy=generate(slot,prompt,32)[0].tolist()
                expected=previous(m,prompt[0].tolist(),32)
                rows.append(dict(arm=name,seed=seed,doc=j,positions=len(errors),max_abs=float(torch.stack(errors).max()),
                                 greedy_steps=32,changed=sum(int(u!=v) for u,v in zip(greedy,expected))))
            print(name,seed,rows[-1]['max_abs'],rows[-1]['changed'],flush=True)
            del slot,old,m
    dest=D
    dest.mkdir(exist_ok=True,parents=True)
    (dest/('validation.json' if mode=='arena' else 'compact_validation.json')).write_text(json.dumps(rows,indent=2))
    assert max(r['max_abs'] for r in rows)==0 and sum(r['changed'] for r in rows)==0
if __name__=='__main__':main()
