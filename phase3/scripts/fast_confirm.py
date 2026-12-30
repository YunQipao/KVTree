"""Additional warm-up sensitivity run for the primary compact comparison."""
import json,torch
from scripts.fast_bench import bench,prepare_model
from scripts.fast_io import load,D,ARMS,SEEDS,setup

@torch.inference_mode()
def main():
    setup()
    path=D/'confirm'
    path.mkdir(exist_ok=True,parents=True)
    for i,s in enumerate(SEEDS,1):
        for a in ARMS[i:]+ARMS[:i]:
            dest=path/f'{a}_{s}.json'
            if dest.exists():continue
            model=prepare_model(load(f'{a}_{s}').cpu().bfloat16(),'compact')
            r=bench(model,1,2048,'compact',s,a,warmups=15,repeats=15)
            del model
            dest.write_text(json.dumps(r,allow_nan=False))
            print(a,s,flush=True)

if __name__=='__main__':main()
