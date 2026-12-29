"""Frozen architecture, batch, optimizer and evaluation settings."""
from pathlib import Path
from dataclasses import asdict, replace
import math, hashlib, json, os
import numpy as np
import torch
from torch.nn import functional as F
from src.models.native_tree import TreeConfig, NativeTreeLM, TreeCache, ops, TorchOps, forward as symmetric_forward
from src.models.native_tree_kv import KVConfig, KVTreeLM, forward as split_forward
from scripts.p0base_stats import SPECS

P=Path('datasets/fineweb')
Q=Path('datasets/replication_34')
DATA=Path('datasets/plus')
OUT=Path('work/runs')
LOG=Path('work/logs')
CK=Path('work/checkpoints')
SEEDS=list(range(6202,6210))
FULL_SEED=6205
METHODS=list(SPECS)
TAGS=[f'{n}_{s}' for s in SEEDS for n in METHODS]
B,T=8,512
MANIFEST='1fc6394b09ef3ac3cf8d6c200b117fc9d9a3961f05efb6b48a7822125678ccc9'
HELD='ca109ede273a2fbca370e46ea1d71df5193b1d1658e64410c8ebd1fc5d69c9e0'
DATA_HASH='f89e36adf40ec732a3296bb89b441baa15f218fd002f9be859f507cb2b3ccdbf'

def config(name):
    _,method,heads,k,v,w,_,_=SPECS[name]
    c=TreeConfig(method=method,window=w,vocab=50257,width=320,layers=8,
                 heads=10,kv_heads=heads,delta=k or 8,ff=1024)
    return KVConfig(**vars(c),value_rank=v) if k!=v else c

def model_for(c,seed):
    return (KVTreeLM if isinstance(c,KVConfig) else NativeTreeLM)(c,seed)

def forward(c,*args,**kw):
    return (split_forward if isinstance(c,KVConfig) else symmetric_forward)(c,*args,**kw)

def setup(check_data=True):
    if check_data:
        assert sha(P/'manifest.json')==MANIFEST
        assert sha(Q/'manifest.json')==HELD
        assert sha(DATA/'manifest.json')==DATA_HASH
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    for d in (OUT,LOG,CK):d.mkdir(parents=True,exist_ok=True)

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def dump(file,record):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    temp.replace(file)

def tokens(split,n):
    manifest=json.loads((P/'manifest.json').read_text())
    chunks=[]
    for row in manifest['splits'][split]['shards']:
        src=P/split/row['file']
        assert sha(src)==row['sha256']
        data=np.load(src,mmap_mode='r')
        assert len(data)==row['tokens'] and data.max()<50257
        chunks.append(data[:n])
        n-=len(chunks[-1])
        if not n:break
    assert not n
    return np.concatenate(chunks)

def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1,fused=True)

TOTAL=100_000_000
SIZE=4096
COUNTS=[]
MARKS={}
for size in (20_000_000,30_000_000,50_000_000):
    q,r=divmod(size,SIZE)
    if size==20_000_000:COUNTS.extend([SIZE]*q+[r])
    else:COUNTS.extend([SIZE]*(q-1)+[(SIZE+r)//2,(SIZE+r)//2])
    MARKS[len(COUNTS)]=sum(COUNTS)
STEPS=len(COUNTS)
CURSOR=[0]+np.cumsum(COUNTS).tolist()
assert STEPS==24416 and list(MARKS.values())==[20000000,50000000,TOTAL]
def prepare():
    import torch
    fp=DATA/'train.npy'
    digest=lambda x:hashlib.sha256(x).hexdigest()
    meta=json.loads((DATA/'manifest.json').read_text())
    assert digest(fp.read_bytes())==meta['train']['sha256']
    x=np.load(fp,mmap_mode='r')[:TOTAL+1]
    assert len(x)==TOTAL+1 and digest(x.tobytes())==meta['stream']
    assert digest(x[:20000001].tobytes())=='e2a95b281f7021de90d054250e557c718eeae1c52e6e58f57f677a553541df31'
    xx=np.full((STEPS,SIZE),50256,dtype=np.int64)
    yy=np.full_like(xx,-100)
    for i,n in enumerate(COUNTS):
        j=CURSOR[i]
        xx[i,:n]=x[j:j+n]
        yy[i,:n]=x[j+1:j+n+1]
    assert (yy!=-100).sum()==TOTAL
    return torch.from_numpy(xx).view(-1,8,512).cuda(),torch.from_numpy(yy).view(-1,8,512).cuda(),meta['stream']

def lr(i):
    if i<=100:return .001*i/100
    return .0001+.00045*(1+math.cos(math.pi*(i-100)/(STEPS-100)))

def evaluation_data(split,mini=False):
    assert split in ('val','test')
    if split=='test':
        assert not mini and all((CK/(tag+'_final.pt')).exists() for tag in TAGS)
    info=json.loads((P/'manifest.json').read_text())['splits'][split]
    index=P/split/'docs.jsonl'
    assert sha(index)==info['index_sha256']
    docs=[json.loads(k) for k in index.read_text().splitlines()]
    ids=tokens(split,info['tokens'])
    assert len(docs)==info['documents']
    if mini:docs=docs[:128]
    rows=[]
    for idx,d in enumerate(docs):
        off=d['offset']
        n=d['length']-1
        assert n>0 and ids[off+n]==50256
        if mini:n=min(T,n)
        for j in range(0,n,T):
            rows.append((idx,off+j,min(n-j,T)))
    xx=np.full((len(rows),T),50256,dtype=np.int64)
    yy=np.full_like(xx,-100)
    lens=np.zeros(len(docs),np.int64)
    keys=[]
    for i,(idx,start,n) in enumerate(rows):
        xx[i,:n]=ids[start:start+n]
        yy[i,:n]=ids[start+1:start+n+1]
        keys.append(idx)
        lens[idx]+=n
    assert int(lens.sum())==int((yy!=-100).sum())
    if not mini:assert int(lens.sum())==info['tokens']-info['documents']
    return (torch.as_tensor(xx,device='cuda'),torch.as_tensor(yy,device='cuda'),np.array(keys),lens,
            [d['doc_hash'] for d in docs])

class StaticOps(TorchOps):
    """Cache the original RoPE/casual masks by full contents for fixed-length forward."""
    def __init__(self):self.buffers={}
    def tensor(self,x,dtype):
        key=(x.shape,x.tobytes(),dtype)
        if key not in self.buffers:
            self.buffers[key]=torch.as_tensor(x,dtype=dtype,device='cuda')
        return self.buffers[key]
    def const(self,x,like):return self.tensor(x,like.dtype)
    def attention(self,q,k,v,allow,d):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=self.tensor(allow,torch.bool))

@torch.inference_mode()
def evaluate(m,sample,shuffle=False,batch=4):
    m.eval()
    xs,ys,keys,lens,hashes=sample
    if shuffle:
        rng=torch.Generator().manual_seed(1701)
        assert len(lens)==len(xs)
        xs=xs.clone()
        for i,n in enumerate(lens):
            xs[i,:n]=xs[i,:n].index_select(0,torch.randperm(n,generator=rng).cuda())
    chunks=[]
    for x,y in zip(xs.split(batch),ys.split(batch)):
        z=m(x)
        raw=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none')
        chunks.append(raw.reshape_as(y).double().sum(1))
        del z,raw
    totals=np.bincount(keys,weights=torch.cat(chunks).cpu().numpy(),minlength=len(lens))
    assert np.isfinite(totals).all()
    return dict(nll=float(totals.sum()/lens.sum()),loss_sums=totals.tolist(),targets=lens.tolist(),
                tokens=int(lens.sum()),documents=len(lens),ids=hashes)
def new_sample():
    assert sha(Q/'manifest.json')==HELD
    meta=json.loads((Q/'manifest.json').read_text())
    assert meta['base_manifest']==MANIFEST
    assert sha(Q/'tokens.npy')==meta['tokens_sha256'] and sha(Q/'docs.jsonl')==meta['index_sha256']
    stream=np.load(Q/'tokens.npy')
    records=[json.loads(line) for line in (Q/'docs.jsonl').read_text().splitlines()]
    rows=[]
    ids=[]
    lengths=[]
    cursor=0
    for idx,r in enumerate(records):
        assert r['offset']==cursor and stream[cursor+r['length']-1]==50256
        n=r['length']-1
        ids.append(r['doc_hash'])
        lengths.append(n)
        for j in range(0,n,T):
            rows.append((idx,cursor+j,min(T,n-j)))
        cursor+=n+1
    x=np.full((len(rows),T),50256,np.int64)
    y=np.full_like(x,-100)
    for i,(idx,offset,n) in enumerate(rows):
        x[i,:n]=stream[offset:offset+n]
        y[i,:n]=stream[offset+1:offset+n+1]
    assert len(set(ids))==len(records)==meta['documents']==976
    assert sum(lengths)==(y!=-100).sum()==meta['targets']==901116 and cursor==len(stream)
    return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda(),np.asarray([t[0] for t in rows]),np.asarray(lengths),ids

def unseen():
    info=json.loads((DATA/'manifest.json').read_text())['heldout']
    assert sha(DATA/'heldout.jsonl')==info['index'] and sha(DATA/'heldout.npy')==info['sha256']
    s=np.load(DATA/'heldout.npy')
    rows=[json.loads(line) for line in (DATA/'heldout.jsonl').read_text().splitlines()]
    ids=[];lens=[];idx=[];xs=[];ys=[]
    off=0
    for i,d in enumerate(rows):
        n=d['length']-1
        assert off==d['offset'] and d['group'] in (120,121) and s[off+n]==50256
        ids.append(d['doc_hash']);lens.append(n)
        for j in range(0,n,T):
            count=min(T,n-j)
            sub=s[off+j:off+j+count+1].astype('int64')
            xs.append(np.pad(sub[:-1],(0,T-count),constant_values=50256))
            ys.append(np.pad(sub[1:],(0,T-count),constant_values=-100))
            idx.append(i)
        off+=n+1
    assert off==len(s) and len(set(ids))==info['documents'] and sum(lens)==len(s)-len(ids)
    return torch.tensor(np.stack(xs),device='cuda'),torch.tensor(np.stack(ys),device='cuda'),np.array(idx),np.array(lens),ids
