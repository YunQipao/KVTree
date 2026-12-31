"""P0-8 common relay path and P0-9 StarV-only candidates."""
from scripts import star100_runtime as prev
from scripts.star100_runtime import train, bench, pack, Keys, DeepRuntime
from src.models.native_tree import NativeTreeLM, TreeConfig
import sys, torch, json

ARMS=('GQA5','CLA','MQA','C82','T82','StarV')
D=train.D.with_name('p079')
GQA5=train.WEIGHTS.parent/'history_plus_weights'
INDEX=train.D.parent/'history_plus/evaluation'

class NarrowTile(Keys):
    # Only the StarV producer changes. Keep the two-warp ordered reducer.
    tile_warps=1

class Tail(Keys):
    cover_tail=True

def model(a,s):
    if a=='GQA5':
        tag=f'gqa_{s}'
        path=GQA5/(tag+'_final.pt')
        assert train.sha(path)==json.loads((INDEX/(tag+'.json')).read_text())['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True)
        meta=ck['record']['meta']
        assert ck['token_cursor']==100000000 and meta['run']==tag
        c=TreeConfig(**meta['config'])
        assert (c.method,c.kv_heads,c.window)==('gqa',5,0)
        m=NativeTreeLM(c,s)
        m.load_state_dict(ck['model'])
        return m.eval()
    if a=='MQA':return bench.load(f'mqa_{s}').cpu()
    return bench.load(f'cla2_{s}').cpu() if a=='CLA' else train.load_trial(f'{a}_{s}')

def modes(a,b,n):
    return ('relay','fused','keys','narrow','tail') if a=='StarV' else ('relay',)

def slot(p,b,n,steps,mode):
    if mode=='relay':
        run=DeepRuntime(p,b,n,steps,'relay')
        assert not getattr(run,'residual_fusion',False) and not hasattr(run,'prefix')
        return run
    if p.config.method!='custom':raise ValueError('StarV only')
    if mode=='fused':return prev.Fused(p,b,n,steps,'relay')
    return {'keys':Keys,'narrow':NarrowTile,'tail':Tail}[mode](p,b,n,steps)

def main(action):
    train.setup()
    D.mkdir(exist_ok=True,parents=True)
    opts=dict(D=D,model=model,modes=modes,pack_model=pack,slot=slot)
    if action in ('smoke','check'):
        for s in bench.SEEDS_V2[:1] if action=='smoke' else bench.SEEDS_V2:
            for a in ARMS:bench.check(a,s,action=='smoke',**opts)
    elif action=='measure':
        bench.measure(NAMES=ARMS,variants=modes('StarV',1,128),**opts)
    elif action=='profile':
        for a in ARMS:
            for s in bench.SEEDS_V2:assert (D/'checks'/f'{a}_{s}.json').exists()
        prev.D,prev.ARMS,prev.model,prev.modes,prev.slot=D,ARMS,model,modes,slot
        prev.profile()
    else:raise ValueError(action)

if __name__=='__main__':main(sys.argv[1])
