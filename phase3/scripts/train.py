"""Official 3B run. One independent arm per process. Atomic restart state."""
import argparse,fcntl,time,os,datetime
from scripts.study import *
from scripts.graph import Graph

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def atomic_save(dst,model,opt,i,record):
    tmp=dst.with_suffix('.tmp')
    retain_opt=not (i==STEPS and record['meta']['seed']!=FULL_SEED)
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict() if retain_opt else None,step=i,
        token_cursor=CURSOR[i],cpu_rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state(),record=record),tmp)
    os.replace(tmp,dst)

def run(tag):
    setup()
    lock=(LOG/(tag+'.lock')).open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=OUT/(tag+'.json')
    final=CK/(tag+'_final.pt')
    resume=CK/(tag+'_resume.pt')
    if final.exists():
        if not path.exists():dump(path,torch.load(final,weights_only=True,map_location='cpu')['record'])
        print('complete',tag)
        return
    name,seed=tag.split('_')
    seed=int(seed)
    torch.manual_seed(seed)
    x,y,stream_sha=prepare()
    val=evaluation_data('val',mini=True)
    c=config(name)
    model=model_for(c,seed)
    init_hash=hashlib.sha256()
    for k,p in model.named_parameters():
        init_hash.update(k.encode())
        init_hash.update(p.detach().numpy().tobytes())
    model.cuda()
    opt=optimizer(model)
    meta=dict(run=tag,seed=seed,config=asdict(c),parents=c.parents,
            parameters=sum(p.numel() for p in model.parameters()),model_sha256=init_hash.hexdigest(),
            train_sha256=stream_sha,manifest=MANIFEST,batch=B,context=T,
            torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    meta['plus_manifest']=DATA_HASH
    meta['retain_optimizer']=seed==FULL_SEED
    first=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        first=state['step']
        assert state['token_cursor']==(CURSOR[first]) and meta==state['record']['meta']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['gpu_rng'])
        record=state['record']
        del state
    else:
        record=dict(meta=meta,started=now(),history=[],restarts=[],grad_checks={},train_s=0.0)
    graph=Graph(model,x[first],y[first])
    match=graph.check(x[first+1],y[first+1])
    print(now(),tag,'capture',match,'start',first,flush=True)
    if first:
        record['restarts'].append(dict(step=first,at=now(),match=match))
    else:
        v=evaluate(model,val)
        record.update(graph_check=match,val_targets=v['tokens'])
        record['history'].append(dict(step=0,tokens=0,val=v['nll'],at=now()))
        print(now(),tag,'initial',v['nll'],flush=True)
    torch.cuda.reset_peak_memory_stats()
    costs=[]
    norms=[]
    counts=[]
    start=time.perf_counter()
    for i in range(first+1,STEPS+1):
        model.train()
        rate=lr(i)
        opt.param_groups[0]['lr']=rate
        loss,gn=graph.replay(x[i-1],y[i-1])
        loss,gn=loss.item(),gn.item()
        if not (math.isfinite(loss) and math.isfinite(gn) and gn>0):
            raise FloatingPointError((tag,i,loss,gn))
        if i in (1,STEPS):
            sizes=torch.stack([p.grad.norm() for p in model.parameters()])
            assert bool((sizes.isfinite() & (sizes>0)).all()),'invalid individual gradients'
            record['grad_checks'][i]=[sizes.min().item(),sizes.max().item()]
        opt.step()
        n=COUNTS[i-1]
        costs.append(loss*n)
        norms.append(gn)
        counts.append(n)
        if i%100 and i not in (50,STEPS) and not (i in MARKS):continue
        torch.cuda.synchronize()
        dur=time.perf_counter()-start
        record['train_s']+=dur
        row=dict(step=i,tokens=CURSOR[i],at=now(),train=sum(costs)/sum(counts),count=sum(counts),
                 lr=rate,grad_norm_mean=sum(norms)/len(norms),grad_norm_max=max(norms),
                 seconds=dur,rate=sum(counts)/dur,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if i%500==0 or i in (50,100,STEPS) or (i in MARKS):
            row['val']=evaluate(model,val)['nll']
        record['history'].append(row)
        print(now(),tag,i,row['tokens'],'loss',round(row['train'],5),'val',round(row.get('val',0),5),
              'tok/s',round(row['rate']),'MiB',round(row['peak_mib']),flush=True)
        if i==STEPS:
            assert sum(r['count'] for r in record['history'][1:])==TOTAL
            assert all(int(s['step'].item())==STEPS for s in opt.state.values())
            added=TOTAL
            record.update(finished=now(),targets=TOTAL,updates=i,
                          tokens_s=added/record['train_s'],peak_mib=torch.cuda.max_memory_allocated()/2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            atomic_save(final,model,opt,i,record)
            dump(path,record)
            if resume.exists():
                saved=torch.load(final,map_location='cpu',weights_only=True)
                assert saved['step']==STEPS and saved['record']['meta']==meta
                del saved
                resume.unlink()
        elif i in MARKS:
            from scripts.evaluate import score
            model.eval()
            row['full_val']=score(model,evaluation_data('val'))['nll']
            atomic_save(resume,model,opt,i,record)
        elif i%(2500)==0 or i==100:
            atomic_save(resume,model,opt,i,record)
        dump(LOG/(tag+'.json'),record)
        costs.clear()
        counts.clear()
        norms.clear()
        start=time.perf_counter()
    print(now(),tag,'DONE',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',choices=TAGS)
    run(ap.parse_args().run)
