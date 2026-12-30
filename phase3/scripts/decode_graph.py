"""Greedy CUDA Graph inference for the matched Tree and GQA checkpoints."""
import argparse,json
import torch
from scripts.runtime_io import setup, load
from src.models.graph_runtime import GraphRuntime

@torch.inference_mode()
def generate(slot,ids,count):
    if count<1 or slot.t+count-1>slot.cap:raise ValueError('output outside slot capacity')
    if ids.min().item()<0 or ids.max().item()>=slot.c.vocab:raise ValueError('invalid token')
    prediction=slot.prefill(ids)
    out=[prediction.argmax(-1)]
    for _ in range(count-1):
        out.append(slot.decode(out[-1]).argmax(-1))
    return torch.cat(out,dim=1)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['treek12v4','gqa2'])
    p.add_argument('ids',type=int,nargs='+')
    p.add_argument('--seed',type=int,default=6205,choices=range(6202,6210))
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--variant',choices=['hybrid','parallel','graph','fused','prealloc'],default='hybrid')
    args=p.parse_args()
    setup()
    m=load(f'{args.method}_{args.seed}').bfloat16()
    slot=GraphRuntime(m,1,len(args.ids),max(1,args.count-1),args.variant)
    tokens=torch.tensor([args.ids],device='cuda',dtype=torch.long)
    print(json.dumps(generate(slot,tokens,args.count)[0].tolist()))
if __name__=='__main__':main()
