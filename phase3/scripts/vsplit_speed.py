"""Verify full-vocabulary checks and paired exclusive-GPU timing results."""
from scripts.vsplit_summary import D,read,write,FIRST
from statistics import median
import numpy as np

def main(extended=False):
    dest=D.with_name('v8') if extended else D
    shapes=((1,128),(1,512),(1,2048),(1,8000),(4,512),(4,2048),(4,4096))
    arms=('StarV','RankV','T82','Joint','GQA2','T82_prior') if extended else ('Joint','T82','GQA2')
    checks=[]
    table=[]
    versions=set()
    for label in arms:
        a=label.split('_')[0]
        root=dest if label in ('StarV','RankV','T82') else D
        exact=[]
        slots={}
        for s in FIRST:
            rec=read(root/'checks'/f'{a}_{s}.json')
            assert len(rec)==12
            for r in rec:
                assert r['arm']==a and r['seed']==s and r['mode']=='relay'
                assert r['mismatch']==r['repeated']==r['changed']==r['max_abs']==0
                slots[s,r['batch'],r['length']]=r['capacity']
                exact.append(r)
        assert sum(r['positions'] for r in exact)==2178 and sum(r['greedy'] for r in exact)==384
        checks.append(dict(arm=label,**{key:sum(r[key] for r in exact) for key in ['positions','mismatch','repeated','greedy','changed']}))
        for b,n in shapes:
            values=[]
            for s in FIRST:
                r=read(root/'times'/f'{a}_{s}_relay_{b}_{n}.json')
                assert (r['arm'],r['seed'],r['variant'],r['batch'],r['n'])==(a,s,'relay',b,n)
                versions.add(tuple(r[k] for k in ('gpu','torch','triton','cuda')))
                assert len(r['trials'])==9 and r['warmups']==10 and r['steps']==32
                cap=b*2*((n+32)*1024 if a=='GQA2' else 5*((n+32)*134+7*32*64))
                assert slots[s,b,n]==r['capacity']==r['end_capacity']==cap
                assert len({(t['first'],t['last']) for t in r['trials']})==1
                values.extend(r['trials'])
            def samples(k):return [t[k] for t in values]
            dt=samples('decode_ms')
            table.append(dict(arm=label,batch=b,length=n,trials=len(dt),prefill_ms=median(samples('prefill_ms')),
                decode_ms=median(dt),p10=float(np.quantile(dt,.1)),p90=float(np.quantile(dt,.9)),
                throughput=b*1000/median(dt),peak_mib=max(samples('peak'))/2**20,
                reserved_mib=max(samples('reserved'))/2**20,kv_mib=cap/2**20))
    assert len(versions)==1
    pairs=[]
    for b,n in shapes:
        current={q['arm']:q for q in table if q['batch']==b and q['length']==n}
        keys=[('Joint','T82'),('Joint','GQA2')]
        if extended:keys=[(x,y) for x in ('StarV','RankV') for y in ('T82','Joint','GQA2')]+[('T82','T82_prior')]
        for x,y in keys:
            j,ref=current[x],current[y]
            pairs.append(dict(arm=x,ref=ref['arm'],batch=b,length=n,
                **{k+'_pct':100*(j[k]/ref[k]-1) for k in ('prefill_ms','decode_ms','peak_mib','reserved_mib','kv_mib')}))
    write('checks',checks,dest)
    write('performance',table,dest)
    write('speed_pairs',pairs,dest)
    print('Verified',len(table),'timing cells,',sum(t['trials'] for t in table),'trials',versions)
if __name__=='__main__':main()
