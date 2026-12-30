"""Unchanged BF16 runtime with dynamically growing caches."""
from scripts.fast_io import setup,D,SEEDS
from scripts.runtime_bench import SPECS,measure
D=D.with_name(D.name.replace('fast','deep'))
if __name__=='__main__':
    setup()
    dest=D/'base'
    dest.mkdir(exist_ok=True,parents=True)
    SPECS['treek8v4']=('T84','tree',5,8,4,32,26557440,3169920)
    names=['gqa2','treek8v4','residualk8v4']
    for j,seed in enumerate(SEEDS):
        for arm in names[j:]+names[:j]:
            measure(arm,seed,'fixed',[('compact',1,2048)],dest)
