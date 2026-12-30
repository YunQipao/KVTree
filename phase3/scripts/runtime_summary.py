"""Collect fixed-path runtime, accuracy, cache and small topology checks. CPU only."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median,stdev
import sys,math,csv,json

ARMS=('C88','C124','C84','T124','GQA2','MQA','CLA2')
MIB=2**20

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def js(p):
    return json.loads(p.read_text())
def export(dest,rows):
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        # Standardize insignificant libm differences across Python/OS builds.
        for row in rows:
            w.writerow({k:(format(v,'.12g') if isinstance(v,float) and dest.name in
                       ('topology.csv','precision.csv') else v) for k,v in row.items()})

def audit(d,prior):
    rows=[js(p) for p in sorted((d/'audit').glob('*.json'))]
    assert len(rows)==56 and {(r['arm'],r['seed']) for r in rows}=={(a,s) for a in ARMS for s in range(6202,6210)}
    checks=defaultdict(list)
    mini=[]
    for r in rows:
        for t in r['checks']:
            for k in ('same','compact_full','materialized_full'):checks[t['case'],k].append(t[k])
        if 'mini' in r:
            checks['last_B4','compact_full'].append(r['batch4'])
            q=r['mini']
            mini.append(dict(arm=r['arm'],targets=q['positions'],fp32_ppl=math.exp(q['fp32']),
                old_bf16_ppl=math.exp(q['bf16']),fixed_ppl=math.exp(q['fixed']),
                ppl_pct_vs_fp32=100*math.expm1(q['fixed']-q['fp32']),
                old_top1_changes=q['changed_old'],fixed_top1_changes=q['changed_fixed']))
    assert len(mini)==7
    table=[]
    for t in read(prior/'audit_summary.csv'):
        if t['arm']=='all' and t['dtype']=='torch.bfloat16':
            table.append(dict(case='original',engine='legacy',comparison=t['check'],n=int(t['n']),
                              failed=int(t['failed']),max_abs=float(t['max_abs']),max_rel=float(t['max_rel']),changed=''))
    assert len(table)==3
    sizes=dict(original=168,validation=49,batch=21,long=21,last_B4=7)
    for (case,k),data in sorted(checks.items()):
        assert len(data)==sizes[case]
        table.append(dict(case=case,engine='fixed',comparison=k,n=len(data),failed=sum(not x['passed'] for x in data),
            max_abs=max(x['max_abs'] for x in data),max_rel=max(x['rel_l2'] for x in data),changed=sum(x['top1'] for x in data)))
    assert len(table)==16
    export(d/'consistency.csv',table)
    export(d/'precision.csv',mini)
    print('consistency',sum(t['n'] for t in table[3:]),'failed',sum(t['failed'] for t in table[3:]))
    print('drift',sum(t['targets'] for t in mini),sum(t['old_top1_changes'] for t in mini),
          sum(t['fixed_top1_changes'] for t in mini),mean(t['ppl_pct_vs_fp32'] for t in mini))

def timing(d):
    runs=defaultdict(list)
    paired={}
    rows=[js(p) for p in sorted((d/'timings').glob('*.json'))]
    assert len(rows)==90
    for r in rows:
        assert r['steps']==32 and len(r['trials'])==9
        key=tuple(r[k] for k in ('engine','arm','mode','batch','length'))
        assert r['seed'] in (6205,6208)
        for t in r['trials']:
            assert all(math.isfinite(v) for v in t.values())
            assert min(t['prefill_ms'],t['decode_ms'])>0 and t['peak']>=t['base']+t['cache_bytes']
        last={q['last'] for q in r['trials']}
        assert len(last)==1
        if r['engine']=='fixed' and r['arm']=='T124':
            cmp=(r['seed'],r['batch'],r['length'])
            assert paired.setdefault(cmp,last)==last
        runs[key].append(r)
    assert len(paired)==10 and len(runs)==50
    perf=[]
    for (engine,arm,mode,b,n),group in sorted(runs.items()):
        assert sorted(t['seed'] for t in group)==([6205,6208] if engine=='fixed' else [6205])
        trials=[s for r in group for s in r['trials']]
        def vals(k):return [t[k] for t in trials]
        assert len(set(vals('cache_bytes')))==1
        p=median(vals('prefill_ms'))
        g=median(vals('decode_ms'))
        row=dict(engine=engine,arm=arm,mode=mode,batch=b,length=n,runs=len(trials),
                 prefill_ms=p,decode_ms=g,prefill_tok_s=b*n*1000/p,decode_tok_s=b*1000/g)
        for k in ('prefill_ms','decode_ms'):
            v=sorted(vals(k))
            for pct in (10,90):row[k+'_p'+str(pct)]=v[math.ceil(pct*len(v)/100)-1]
        for k in ('cache_bytes','base','after_prefill','prefill_peak','decode_peak','peak'):
            row[k.replace('_bytes','')+'_mib']=median(vals(k))/MIB
        row['worst_peak_mib']=max(vals('peak'))/MIB
        perf.append(row)
    export(d/'performance.csv',perf)
    print('performance',len(perf),sum(t['runs'] for t in perf))

def small(d):
    data={}
    for s in (6202,6203,6204):
        new=js(d/f'custom_{s}.json')
        assert new['targets']==20000000 and new['steps']==4883
        assert new['config']['custom_parents']==[-1,0,0,0,1,2,3,3]
        for arm in ('residual','tree','custom'):
            obj=js(d/f'{arm}_{s}.json')
            assert obj['stream']==new['stream'] and obj['init']==new['init']
            for key in ('test','fresh'):
                r=obj[key]
                assert r['ids']==new[key]['ids'] and r['targets']==new[key]['targets']
                assert abs(sum(r['loss_sums'])/sum(r['targets'])-r['nll'])<1e-10
                data[s,arm,key]=r['nll']
    table=[]
    for key in ('test','fresh'):
        for arm,base in [('residual','residual'),('tree','residual'),('custom','residual'),('custom','tree')]:
            values=[data[s,arm,key] for s in (6202,6203,6204)]
            gaps=[data[s,arm,key]-data[s,base,key] for s in (6202,6203,6204)]
            err=4.30265273*stdev(gaps)/math.sqrt(3)
            table.append(dict(sample=key,arm=arm,base=base,n=3,ppl=math.exp(mean(values)),
                          gap_pct=100*math.expm1(mean(gaps)),wins=sum(g<0 for g in gaps),
                          nll_lo=mean(gaps)-err,nll_hi=mean(gaps)+err))
    export(d/'topology.csv',table)
    print('topology',table[2:4])

if __name__=='__main__':
    d=Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/runtime')
    prior=Path(sys.argv[2]) if len(sys.argv)>2 else Path('results')
    audit(d,prior)
    timing(d)
    small(d)
