"""Serial, fixed-shape graph generation. Default to exact ordered tiles."""
import torch,argparse,json
from scripts.deep_check import setup,load,pack_model,slot,ARMS,MODES
from scripts.fast_io import SEEDS
from scripts.decode_graph import generate

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=ARMS)
    p.add_argument('ids',nargs='+',type=int)
    p.add_argument('--seed',type=int,choices=SEEDS,default=6202)
    p.add_argument('--mode',choices=MODES+('relay',),default='relay',help='split is approximate')
    p.add_argument('--count',type=int,default=32)
    args=p.parse_args()
    setup()
    weights=pack_model(load(f'{args.model}_{args.seed}')).cuda()
    ids=torch.tensor([args.ids],dtype=torch.long,device='cuda')
    run=slot(weights,1,len(args.ids),max(1,args.count-1),args.mode)
    print(json.dumps(generate(run,ids,args.count)[0].tolist()))
if __name__=='__main__':main()
