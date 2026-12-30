"""Observe allocator requests inside captured forwards, outside timing runs."""
import torch,json,gc
from scripts.deep_check import setup,D,load,pack_model,DeepRuntime,PackedRuntime,ARMS,MODES
from scripts.fast_profile import measure,category

class Observe:
    def _forward(self,ids):
        if not torch.cuda.is_current_stream_capturing():return super()._forward(ids)
        before=torch.cuda.memory_stats()
        z=super()._forward(ids)
        after=torch.cuda.memory_stats()
        self.observed.append(dict(tokens=ids.shape[1],
            requests=after['allocation.all.allocated']-before['allocation.all.allocated'],
            bytes_requested=after['allocated_bytes.all.allocated']-before['allocated_bytes.all.allocated']))
        return z
class Prior(Observe,PackedRuntime):pass
class Current(Observe,DeepRuntime):pass

@torch.inference_mode()
def main(relay=False):
    setup()
    rows=[]
    for arm in ARMS:
        p=pack_model(load(arm+'_6202')).cuda()
        x=torch.arange(2048,device='cuda')[None,:]
        token=x[:,:1]
        for mode in (('relay',) if relay else ('compact',)+MODES):
            gc.collect()
            torch.cuda.empty_cache()
            cls=Prior if mode=='compact' else Current
            obj=cls.__new__(cls)
            obj.observed=[]
            obj.__init__(p,1,2048,32,mode)
            assert [s['tokens'] for s in obj.observed]==[2048,1]
            obj.prefill(x)
            for _ in range(4):obj.decode(token)
            prof=measure(lambda:obj.decode(token),8)
            rows.append(dict(arm=arm,mode=mode,observed=obj.observed,decode=prof))
            print(arm,mode,[s['requests'] for s in obj.observed],round(prof['count']),flush=True)
            del obj
        del p
    (D/('relay_probe.json' if relay else 'probe.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
