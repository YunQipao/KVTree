"""P0 matched extensions. Preserve the original V2 training loop and schedule."""
from scripts import v2_trial as base
from scripts.v2_split import config_for, SplitGraph, AdaptiveLM, STAR, BASE
from pathlib import Path
import argparse

D=base.D.with_name('vsplit')
WEIGHTS=base.WEIGHTS.with_name('vsplit_weights')
WORK=base.WORK.with_name('vsplit_temp')
PARENTS=(-1,0,0,0,0,2,2,3)
RANKS=(0,2,2,1,3,3,2,1)
EXTRA=('T82','T84','C82')
SPLIT=('Joint','Shallow','StarV','RankV')
RUNS=[]
for seq,seeds in [(SPLIT,range(6202,6205)),(EXTRA,range(6205,6210))]:
    for i,s in enumerate(seeds):
        idx=i%len(seq)
        RUNS.extend(f'{a}_{s}' for a in seq[idx:]+seq[:idx])
assert len(set(RUNS))==27

def spec(arm):
    if arm in EXTRA:return base.spec(arm)
    assert arm in SPLIT
    v=PARENTS if arm in ('Joint','Shallow') else STAR if arm=='StarV' else BASE
    return config_for(v=v,vr=RANKS if arm in ('Joint','RankV') else (0,)+(2,)*7)

def params(tag):
    assert tag in RUNS
    return dict(D=D,WEIGHTS=WEIGHTS,spec=spec,model=AdaptiveLM if tag.split('_')[0] in SPLIT else base.KVTreeLM)

def load(tag):
    return base.load_trial(tag,**params(tag))

def run(tag):
    graph=SplitGraph if tag.split('_')[0] in SPLIT else base.TrialGraph
    base.train(tag,WORK=WORK,graph_cls=graph,**params(tag))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tags',nargs='+',choices=RUNS+['all'])
    tags=parser.parse_args().tags
    for tag in (RUNS if tags==['all'] else tags):
        run(tag)
