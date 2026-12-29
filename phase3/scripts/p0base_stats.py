"""Seed-paired and document-paired comparisons of the seven fixed methods."""
import csv, json, math
from itertools import combinations
import numpy as np

# model, implementation, heads, K/V ranks, window, parameters, compact BF16 bytes
SPECS={
    'residual':('C88','residual',5,8,8,32,26606720,3743360),
    'residualk12v4':('C124','residual',5,12,4,32,26606720,3743360),
    'residualk8v4':('C84','residual',5,8,4,32,26557440,3169920),
    'treek12v4':('T124','tree',5,12,4,32,26606720,3743360),
    'gqa2':('GQA2','gqa',2,0,0,0,25918080,4194304),
    'mqa':('MQA','gqa',1,0,0,0,25754240,2097152),
    'cla2':('CLA2','cla',5,0,0,32,26409600,5322240),
}
SETS=dict(val=(1002,988587),test=(982,1012718),fresh=(976,901116),unseen=(1946,1911678))
ARMS=[row[0] for row in SPECS.values()]
COST={row[0]:row[-1] for row in SPECS.values()}
GROUPS={'prior':[6202,6203,6204],'new':list(range(6205,6210)),'all':list(range(6202,6210))}
T95={3:4.30265272975,5:2.7764451051977987,8:2.3646242515927844}
PRIMARY=[('C124','C88'),('C84','C88'),('T124','C124')]
COMPARE=PRIMARY+[('C84','C124'),('T124','C88'),('T124','C84')]
COMPARE+=[(a,b) for a in ARMS[:4] for b in ARMS[4:]]+list(combinations(ARMS[4:],2))
assert len({frozenset(p) for p in COMPARE})==21

def export(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def paired_draws(loss_sums,weights):
    """Use the same sampled document indices for every model and seed."""
    rng=np.random.default_rng(6202)
    num=len(weights)
    flat=loss_sums.reshape(-1,num)
    draws=np.empty((flat.shape[0],10000),np.float64)
    for i in range(0,10000,200):
        pick=rng.integers(0,num,(200,num))
        bins=pick+np.arange(200)[:,None]*num
        freq=np.bincount(bins.ravel(),minlength=200*num).reshape(200,num).astype(np.float64)
        draws[:,i:i+200]=np.einsum('ij,kj->ki',freq,flat)/weights[pick].sum(1)
    return draws.reshape(*loss_sums.shape[:-1],10000)

def comparison(delta,bootstrap,seeds,weights):
    n=len(seeds)
    points=delta.sum(1)/weights.sum()
    avg=float(points.mean())
    half=float(T95[n]*points.std(ddof=1)/math.sqrt(n))
    lo,hi=avg-half,avg+half
    doc_lo,doc_hi=np.quantile(bootstrap.mean(0),[.025,.975])
    rng=np.random.default_rng(1701)
    ix=np.hstack([rng.integers(0,n,(n,200)) for _ in range(50)])
    joint_lo,joint_hi=np.quantile(np.take_along_axis(bootstrap,ix,axis=0).mean(0),[.025,.975])
    return dict(gap=avg,ppl_pct=math.expm1(avg)*100,wins=int(sum(points<0)),ties=int(sum(points==0)),
        seed_lo=lo,seed_hi=hi,doc_lo=float(doc_lo),doc_hi=float(doc_hi),joint_lo=float(joint_lo),joint_hi=float(joint_hi),
        docs=len(weights),doc_wins=int(sum(delta.mean(0)<0)),
        pass_left=bool(avg<=-.02 and max(points)<0 and max(hi,doc_hi)<0),
        pass_right=bool(avg>=.02 and min(points)>0 and min(lo,doc_lo)>0),
        **{str(s):float(points[seeds.index(s)]) if s in seeds else '' for s in GROUPS['all']})

def summarize(runs,scores,weights,audits):
    quality=[];pairs=[];audit=[];frontier=[];rules=[]
    assert len(runs)==56 and len(scores)==224
    for label,seeds in GROUPS.items():
        for arm in ARMS:
            group=[r for r in runs if r['arm']==arm and r['seed'] in seeds]
            assert sorted(r['seed'] for r in group)==seeds
            row=dict(cohort=label,n=len(seeds),**{k:group[0][k] for k in ['arm','heads','k','v','window','parameters','bf16_bytes']})
            for field in ['val20','val50',*SETS]:
                values=[r[field] for r in group]
                row[field]=float(np.mean(values))
                row[field+'_ppl']=math.exp(row[field])
                row[field+'_sd']=float(np.std(values,ddof=1))
            quality.append(row)
    for f in SETS:
        weights_f=np.asarray(weights[f])
        loss=np.array([[scores[a,s,f] for s in GROUPS['all']] for a in ARMS])
        draws=paired_draws(loss,weights_f)
        for label,seeds in GROUPS.items():
            subset=[q for q in quality if q['cohort']==label]
            use=[GROUPS['all'].index(s) for s in seeds]
            for a,b in COMPARE:
                i,j=ARMS.index(a),ARMS.index(b)
                r=comparison(loss[i,use]-loss[j,use],draws[i,use]-draws[j,use],seeds,weights_f)
                pairs.append(dict(cohort=label,n=len(seeds),sample=f,left=a,right=b,primary=(a,b) in PRIMARY,**r))
            for row in subset:
                better=[q['arm'] for q in subset if q['bf16_bytes']<=row['bf16_bytes'] and q[f]<=row[f] and
                    (q['bf16_bytes']<row['bf16_bytes'] or q[f]<row[f])]
                frontier.append(dict(cohort=label,sample=f,arm=row['arm'],ppl=row[f+'_ppl'],
                    bf16_bytes=row['bf16_bytes'],frontier=not better,dominated_by=' '.join(better)))
    for label,seeds in GROUPS.items():
        for a,b in COMPARE:
            rows=[q for q in pairs if (q['left'],q['right'],q['cohort'])==(a,b,label) and q['sample']!='val']
            assert len(rows)==3
            main=next(t for t in rows if t['sample']=='test')
            upper=max(max(q['seed_hi'],q['doc_hi']) for q in rows)
            lower=min(min(q['seed_lo'],q['doc_lo']) for q in rows)
            rules.append(dict(cohort=label,left=a,right=b,lower=lower,upper=upper,
                advantage_left=main['pass_left'] and all(q['gap']<0 for q in rows),
                advantage_right=main['pass_right'] and all(q['gap']>0 for q in rows),
                strict_saving_left=COST[a]<COST[b] and upper<=0,
                strict_saving_right=COST[b]<COST[a] and lower>=0))
    for a in ['all',*ARMS]:
        for dtype in ['torch.float32','torch.bfloat16']:
            for check in ['same','compact_full','materialized_full']:
                vals=[r for r in audits if r['dtype']==dtype and r['check']==check and (a=='all' or a==r['arm'])]
                assert len(vals)==(168 if a=='all' else 24)
                audit.append(dict(arm=a,dtype=dtype,check=check,n=len(vals),failed=sum(not r['passed'] for r in vals),
                    max_abs=max(r['max_abs'] for r in vals),max_rel=max(r['rel_l2'] for r in vals)))
    return dict(quality=quality,comparisons=pairs,audit_summary=audit,frontier=frontier,decisions=rules)

def save_summary(dest,result):
    for key in ['quality','comparisons','audit_summary','frontier','decisions']:
        export(dest/(key+'.csv'),result[key])
    (dest/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
