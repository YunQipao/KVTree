"""Paired replay on validation inputs for the hybrid path, across all seeds."""
import json,torch
from scripts.runtime_io import load,setup,D,evaluation_data
from scripts.decode_bf16 import generate as previous
from scripts.decode_graph import generate
from src.models.graph_runtime import GraphRuntime
from src.models.runtime_bf16 import BF16Runtime,TreeCache

@torch.inference_mode()
def main():
    setup()
    x,_,_,lengths,_=evaluation_data('val',True)
    x=x[lengths==512][:2]
    assert x.shape==(2,512)
    rows=[]
    for seed in range(6202,6210):
        for name in ('treek12v4','gqa2'):
            m=load(f'{name}_{seed}').bfloat16()
            old=BF16Runtime(m,512)
            slot=GraphRuntime(m,1,480,32,'hybrid')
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
    dest=D.parent/'gpu_3b_opt'
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'validation.json').write_text(json.dumps(rows,indent=2))
    assert max(r['max_abs'] for r in rows)==0 and sum(r['changed'] for r in rows)==0
if __name__=='__main__':main()
