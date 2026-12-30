"""Conditional system comparison. Use the same relay path on all three models."""
import sys
from scripts import v2_runtime as bench
from scripts.vsplit_trial import D,load,base

ARMS=('Joint','T82','GQA2')
def model(arm,seed):
    return load(f'Joint_{seed}') if arm=='Joint' else bench.model(arm,seed)

def modes(arm,b,n):
    return ['relay']

def pack(m):
    return bench.pack_model(m,split=hasattr(m.config,'vp'))

if __name__=='__main__':
    base.setup_trial()
    options=dict(D=D,model=model,modes=modes,pack_model=pack)
    if sys.argv[1]=='quick':
        bench.check('Joint',6202,True,**options)
    elif sys.argv[1]=='check':
        for s in base.SEEDS_V2:
            for a in ARMS:
                bench.check(a,s,**options)
    elif sys.argv[1]=='measure':
        bench.measure(NAMES=ARMS,**options)
    else:raise ValueError(sys.argv[1])
