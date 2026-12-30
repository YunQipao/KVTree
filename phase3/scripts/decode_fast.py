"""Greedy token-ID inference with one packed slot and fixed prompt size."""
import argparse,json,torch
from scripts.fast_io import setup,load,ARMS,SEEDS
from scripts.decode_graph import generate
from src.models.fast_runtime import pack_model,PackedRuntime

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=ARMS)
    parser.add_argument('ids',nargs='+',type=int)
    parser.add_argument('--count',type=int,default=32)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=6202)
    parser.add_argument('--mode',choices=['arena','ordered','packed'],default='compact')
    args=parser.parse_args()
    setup()
    m=pack_model(load(f'{args.method}_{args.seed}')).cuda()
    slot=PackedRuntime(m,1,len(args.ids),max(1,args.count-1),args.mode)
    ids=torch.tensor([args.ids],dtype=torch.long,device='cuda')
    print(json.dumps(generate(slot,ids,args.count)[0].tolist()))
if __name__=='__main__':main()
