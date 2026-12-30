"""Verify matched initializations and freeze all 27 endpoints before final scoring."""
from scripts.vsplit_trial import D, RUNS, EXTRA, SPLIT, WEIGHTS, base, load, config_for, AdaptiveLM
from scripts.v2_eval import score, data
import torch, json, gc

def main():
    base.setup_trial()
    records={}
    for s in range(6202,6210):
        cohort=EXTRA+SPLIT if s<6205 else EXTRA
        for a in cohort:
            tag=f'{a}_{s}'
            root,weights=(D,WEIGHTS) if tag in RUNS else (base.D,base.WEIGHTS)
            row=json.loads((root/'runs'/(tag+'.json')).read_text())
            assert row['meta']['tag']==tag and row['targets']==base.TOTAL and row['steps']==base.STEPS
            assert (weights/(tag+'_final.pt')).is_file()
            if tag not in RUNS:
                ref=json.loads((root/'eval'/(tag+'.json')).read_text())
                assert ref['digest']==row['digest'] and ref['tag']==tag
            records[a,s]=row
        assert len({records[a,s]['meta']['common'] for a in cohort})==1
        same=[a for a in cohort if a not in ('T84','RankV','Joint')]
        assert len({records[a,s]['meta']['init'] for a in same})==1
        if s<6205:assert records['Joint',s]['meta']['init']==records['RankV',s]['meta']['init']
    data.enable_eval(WEIGHTS,RUNS)
    sets={k:base.evaluation_data(k) for k in ('val','test')}
    assert int(sets['val'][3].sum())==988587 and int(sets['test'][3].sum())==1012718
    x=sets['val'][0][:2]
    for seed in base.SEEDS_V2:
        ref=base.load_trial(f'T82_{seed}').cuda()
        model=AdaptiveLM(config_for(),seed).cuda().eval()
        model.load_state_dict(ref.state_dict())
        with torch.inference_mode():
            assert torch.equal(ref(x),model(x))
        del ref,model
    for tag in RUNS:
        dst=D/'eval'/(tag+'.json')
        arm,s=tag.split('_')
        digest=records[arm,int(s)]['digest']
        if dst.exists():
            rec=json.loads(dst.read_text())
            assert rec['tag']==tag and rec['digest']==digest
            continue
        model=load(tag).cuda()
        result={k:score(model,sample,adaptive=arm in SPLIT) for k,sample in sets.items()}
        result.update(tag=tag,digest=digest)
        base.dump(dst,result)
        print(tag,*(round(result[k]['nll'],7) for k in sets),flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':main()
