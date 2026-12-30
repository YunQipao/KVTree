"""Collect the three matched sets of held-out evaluations."""
from scripts.fast_io import D,ARMS,SEEDS
from scripts.study import CK,OUT,sha
import json
loss={}
for arm in ARMS:
    for seed in SEEDS:
        tag=f'{arm}_{seed}'
        record=json.loads((OUT/'evaluation'/(tag+'.json')).read_text())
        assert record['sha256']==sha(CK/(tag+'_final.pt'))
        loss[tag]={k:record[k]['nll'] for k in ('test','fresh','unseen')}
D.mkdir(exist_ok=True,parents=True)
(D/'accuracy.json').write_text(json.dumps(loss,indent=2))
