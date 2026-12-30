"""Star and per-edge V ranks. Use the same relay path on all three models."""
import sys
from scripts import v2_runtime as bench
from scripts.vsplit_trial import D,load,base

D=D.with_name('v8')
ARMS=('StarV','T82','RankV')
def model(arm,seed):
    return load(f'{arm}_{seed}') if arm!='T82' else bench.model(arm,seed)

def modes(arm,b,n):
    return ['relay']

def pack(m):
    return bench.pack_model(m,split=hasattr(m.config,'vp'))

if __name__=='__main__':
    base.setup_trial()
    D.mkdir(exist_ok=True)
    options=dict(D=D,model=model,modes=modes,pack_model=pack)
    if sys.argv[1]=='quick':
        for a in ('StarV','RankV','Joint'):bench.check(a,6202,True,**options)
    elif sys.argv[1]=='check':
        for s in base.SEEDS_V2:
            for a in ARMS:
                bench.check(a,s,**options)
    elif sys.argv[1]=='measure':
        bench.measure(NAMES=ARMS,**options)
    else:raise ValueError(sys.argv[1])
