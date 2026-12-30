"""Adapter for the seven public checkpoint families."""
from scripts.study import setup, evaluation_data, config, model_for, SPECS, Path, torch, CK, STEPS, TOTAL, asdict, sha, OUT, json

D=Path('work/runtime')

def load(tag):
    name,seed=tag.split('_')
    path=CK/(tag+'_final.pt')
    record=OUT/'evaluation'/(tag+'.json')
    if record.exists():assert sha(path)==json.loads(record.read_text())['sha256']
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['step']==STEPS and data['token_cursor']==TOTAL
    m=model_for(config(name),int(seed))
    meta=data['record']['meta']
    assert meta['run']==tag and meta['config']==asdict(m.config)
    m.load_state_dict(data['model'])
    return m.eval().cuda()
