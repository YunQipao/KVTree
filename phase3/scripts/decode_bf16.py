"""Greedy token-ID inference, using the corrected compact BF16 path by default."""
import argparse, json
import torch
from scripts.runtime_io import load,setup,SPECS
from src.models.runtime_bf16 import BF16Runtime,TreeCache

@torch.inference_mode()
def generate(model,prompt,count,chunk=0):
    if count<1 or chunk<0 or not prompt or any(i<0 or i>=model.config.vocab for i in prompt):
        raise ValueError('invalid prompt, count or chunk size')
    capacity=len(prompt)+count-1
    if capacity>4096:raise ValueError('prompt and output exceed capacity')
    run=BF16Runtime(model.eval().bfloat16(),capacity)
    cache=TreeCache(model.config,'compact')
    x=torch.tensor([prompt],device='cuda',dtype=torch.long)
    for part in x.split(chunk or len(prompt),dim=1):
        z=run(part,cache,last=True)
    answer=[z.argmax(-1)]
    for _ in range(count-1):
        answer.append(run(answer[-1],cache,last=True).argmax(-1))
    return torch.cat(answer,dim=1)[0].tolist()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=SPECS)
    p.add_argument('ids',type=int,nargs='+')
    p.add_argument('--seed',type=int,default=6205,choices=range(6202,6210))
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--chunk',type=int,default=0)
    args=p.parse_args()
    setup()
    model=load(f'{args.method}_{args.seed}')
    print(json.dumps(generate(model,args.ids,args.count,args.chunk)))
if __name__=='__main__':main()
