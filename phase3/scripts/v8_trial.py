"""Five independent replications of each selected design."""
from scripts.vsplit_trial import base, spec, AdaptiveLM, SplitGraph, D, WEIGHTS, WORK
from scripts.v2_eval import score, data
import gc,json,sys,torch

ARMS=('StarV','Joint','RankV')
TAGS=[f'{ARMS[(i+s-6205)%3]}_{s}' for s in range(6205,6210) for i in range(3)]
args=dict(D=D,WEIGHTS=WEIGHTS,spec=spec,model=AdaptiveLM)

def train():
    for tag in TAGS:
        base.train(tag,WORK=WORK,graph_cls=SplitGraph,**args)
        gc.collect()
        torch.cuda.empty_cache()

def evaluate():
    base.setup_trial()
    for tag in TAGS:
        assert (WEIGHTS/(tag+'_final.pt')).exists()
        a,s=tag.split('_')
        meta=json.loads((D/'runs'/(tag+'.json')).read_text())['meta']
        ref=json.loads((D/'runs'/('T82_'+s+'.json')).read_text())['meta']
        assert meta['common']==ref['common'] and meta['cache']==ref['cache'] and meta['params']==ref['params']
        same='T82' if a=='StarV' else 'RankV'
        assert meta['init']==json.loads((D/'runs'/f'{same}_{s}.json').read_text())['meta']['init']
    data.enable_eval(WEIGHTS,TAGS)
    sets={k:base.evaluation_data(k) for k in ('val','test')}
    for tag in TAGS:
        m=base.load_trial(tag,**args).cuda()
        dst=D/'eval'/(tag+'.json')
        digest=base.sha(WEIGHTS/(tag+'_final.pt'))
        if dst.exists():
            assert json.loads(dst.read_text())['digest']==digest
            continue
        result={k:score(m,sample,adaptive=True) for k,sample in sets.items()}
        base.dump(dst,dict(**result,tag=tag,digest=digest))
        print(tag,result['test']['nll'],flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    {'train':train,'eval':evaluate}[sys.argv[1]]()
