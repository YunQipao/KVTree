"""Backend-independent native KVTree, separate from historical Phase 2 implementation.

Zero-based parent indices. Every child generates its own delta from its current
hidden state. There is no post-hoc fit to another model's KV.
"""
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass(frozen=True)
class TreeConfig:
    method: str = 'tree' # gqa, cla, residual, rolling, tree, star, forest, custom
    vocab: int = 256
    width: int = 128
    layers: int = 6
    heads: int = 4
    kv_heads: int = 2
    delta: int = 8
    ff: int = 448
    window: int = 0
    theta: float = 1e6
    custom_parents: tuple = ()
    rolling: bool = False
    tie_embeddings: bool = True

    @property
    def dim(self): return self.width // self.heads
    @property
    def parents(self):
        L = self.layers
        if self.method == 'gqa': return (-1,) * L
        if self.method == 'cla': return tuple(-1 if i%2==0 else i-1 for i in range(L))
        if self.method in ('residual','rolling','rollgqa'): return tuple(i-1 for i in range(L))
        if self.method == 'tree': return tuple(-1 if i==0 else (i-1)//2 for i in range(L))
        if self.method == 'star': return (-1,) + (0,)*(L-1)
        if self.method == 'forest': return tuple(-1 if i%3==0 else i-i%3 for i in range(L))
        if self.method == 'custom': return tuple(self.custom_parents)
        raise ValueError(self.method)

    def validate(self):
        if min(self.vocab,self.width,self.layers,self.heads,self.kv_heads,self.ff)<=0: raise ValueError('positive dimensions')
        if self.width % (2*self.heads) or self.heads % self.kv_heads: raise ValueError('head dimensions')
        if self.method=='rollgqa' and self.window: raise ValueError('rollgqa local/global separate-query attention not implemented; use window=0')
        if self.window<0 or not 1<=self.delta<=self.dim: raise ValueError('window/rank')
        p=self.parents
        if len(p)!=self.layers or any(not isinstance(v,int) or v<-1 or v>=i for i,v in enumerate(p)): raise ValueError('parent must precede child')
        if self.is_rolling and self.dim%self.delta: raise ValueError('rolling needs equally sized slots')
        return self

    @property
    def is_rolling(self): return self.method in ('rolling','rollgqa') or self.rolling

    def shapes(self):
        self.validate()
        h,d,n,r,f=self.width,self.dim,self.kv_heads,self.delta,self.ff
        shapes={'emb':(self.vocab,h),'final_norm':(h,)}
        if not self.tie_embeddings: shapes['lm_head']=(h,self.vocab)
        for i,p in enumerate(self.parents):
            a=f'l{i}_'
            shapes.update({a+'norm':(h,),a+'ff_norm':(h,),a+'q':(h,self.heads*r if self.method=='rollgqa' and p>=0 else h),a+'out':(h,h),
                           a+'gate':(h,f),a+'expand':(h,f),a+'down':(f,h)})
            if p<0 or self.window:
                shapes.update({a+'key':(h,n*d),a+'value':(h,n*d)})
            if p>=0 and self.method!='cla':
                shapes.update({a+'dk':(h,n*r),a+'dv':(h,n*r)})
                if not self.is_rolling:
                    shapes.update({a+'uk':(n,r,d),a+'uv':(n,r,d)})
        return shapes

    def expected_cache(self, tokens, batch, itemsize, mode='compact'):
        if mode not in ('compact','materialized'): raise ValueError(mode)
        nr=sum(p==-1 for p in self.parents); child=self.layers-nr
        total= self.layers*self.dim if mode=='materialized' else nr*self.dim+child*(0 if self.method=='cla' else self.delta)
        return 2*batch*self.kv_heads*itemsize*(tokens*total+child*min(tokens,max(0,self.window-1))*self.dim)

def init_arrays(c, seed, dtype=np.float32):
    """Name-specific seeds keep identical common parameters across topology arms."""
    params={}
    for name,s in c.shapes().items():
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8],'little'))
        if 'norm' in name: a=np.ones(s,dtype=dtype)
        else:
            std=0.02 if name=='emb' else (c.delta**-.5 if name.endswith(('_uk','_uv')) else s[0]**-.5)
            a=rng.normal(0,std,s).astype(dtype)
        params[name]=a
    return params

class TreeCache:
    """Owns only stored roots/deltas and local tails in compact mode."""
    def __init__(self,c,mode='compact'):
        if mode not in ('compact','materialized'): raise ValueError(mode)
        self.config=c; self.mode=mode; self.length=0; self.batch=None
        self.global_kv=[None]*c.layers; self.local_kv=[None]*c.layers
    def nbytes(self,ops):
        return sum(ops.nbytes(t) for pair in self.global_kv+self.local_kv if pair is not None for t in pair)

def forward(c, P, ops, ids, cache=None):
    """Common differentiable forward for the NumPy and Torch backends.
    Cache mode is inference-only. Cache keys remain pre-RoPE.
    """
    if cache is not None:
        if cache.config!=c or ids.shape[0] != (cache.batch if cache.batch is not None else ids.shape[0]): raise ValueError('cache mismatch')
        cache.batch=ids.shape[0]
    B,T=ids.shape; past=0 if cache is None else cache.length
    positions=np.arange(past,past+T); allpos=np.arange(past+T)
    distances=positions[:,None]-allpos[None,:]
    w,h,n,d,r=c.width,c.heads,c.kv_heads,c.dim,c.delta
    x=ops.embed(P['emb'],ids); path=[]; q_path=[]
    depths=[]
    def norm(z,g):
        return z*(ops.mean(z*z,-1,True)+1e-5)**(-.5)*g
    def split(z,count,dim):
        return ops.transpose(z.reshape(B,T,count,dim),(0,2,1,3))
    def rotate(z,pos):
        angles=pos[:,None]*c.theta**(-np.arange(d//2,dtype=np.float64)/(d//2))
        cos=ops.const(np.cos(angles),z); sin=ops.const(np.sin(angles),z)
        a,b=z[...,:d//2],z[...,d//2:]
        return ops.cat((a*cos-b*sin,a*sin+b*cos),-1)
    def join(old,new):
        return tuple(ops.clone(v) for v in new) if old is None else tuple(ops.cat((a,b),-2) for a,b in zip(old,new))
    for i,p in enumerate(c.parents):
        a=f'l{i}_'
        depths.append(0 if p<0 else depths[p]+1)
        z=norm(x,P[a+'norm'])
        if c.method=='rollgqa' and p>=0:
            qraw=ops.cat((q_path[p][...,r:],split(z@P[a+'q'],h,r)),-1)
        else: qraw=split(z@P[a+'q'],h,d)
        q_path.append(qraw)
        q=rotate(qraw,positions)
        own=(split(z@P[a+'key'],n,d),split(z@P[a+'value'],n,d)) if a+'key' in P else None
        if p<0:
            rep=own
            if cache is not None:
                rep=join(cache.global_kv[i],rep); cache.global_kv[i]=rep
        else:
            if c.method=='cla':
                rep=path[p]
                if cache is not None and cache.mode=='materialized':
                    cache.global_kv[i]=tuple(ops.clone(v) for v in rep)
            else:
                delta=(split(z@P[a+'dk'],n,r),split(z@P[a+'dv'],n,r))
                compact=cache is not None and cache.mode=='compact'
                if compact:
                    delta=join(cache.global_kv[i],delta); cache.global_kv[i]=delta
                parent=path[p] if compact or cache is None else tuple(v[...,-T:,:] for v in path[p])
                if c.method=='rollgqa':
                    rep=tuple(ops.cat((v[...,r:],u),-1) for v,u in zip(parent,delta))
                elif c.is_rolling:
                    # Refresh slot in canonical cyclic ordering. This is the
                    # no-permutation equivalent of rotating slots, with
                    # layer-specific Q weights; not claimed official exact code.
                    slot=(depths[i]-1)%(d//r); lo=slot*r; hi=lo+r
                    rep=tuple(ops.cat((v[...,:lo],u,v[...,hi:]),-1) for v,u in zip(parent,delta))
                else:
                    rep=tuple(v+u@P[a+'u'+name][None,...] for v,u,name in zip(parent,delta,('k','v')))
                if cache is not None and not compact:
                    rep=join(cache.global_kv[i],rep); cache.global_kv[i]=rep
        path.append(rep)
        k,v=rep
        allow=distances>=0
        if p>=0 and c.window:
            local=own
            if cache is not None:
                local=join(cache.local_kv[i],local)
                keep=min(past+T,c.window-1)
                cache.local_kv[i]=tuple(ops.clone(t[...,-keep:,:]) for t in local) if keep else None
            lp=allpos[-local[0].shape[-2]:]
            localdist=positions[:,None]-lp[None,:]
            k=ops.cat((rotate(k,allpos),rotate(local[0],lp)),-2)
            v=ops.cat((v,local[1]),-2)
            allow=np.concatenate((distances>=c.window,(localdist>=0)&(localdist<c.window)),-1)
        else: k=rotate(k,allpos)
        k,v=ops.repeat(k,h//n,1),ops.repeat(v,h//n,1)
        att=ops.attention(q,k,v,allow,d)
        x=x+ops.transpose(att,(0,2,1,3)).reshape(B,T,w)@P[a+'out']
        f=norm(x,P[a+'ff_norm'])
        x=x+(ops.silu(f@P[a+'gate'])*(f@P[a+'expand']))@P[a+'down']
    if cache is not None: cache.length+=T
    return norm(x,P['final_norm'])@(ops.transpose(P['emb'],(1,0)) if c.tie_embeddings else P['lm_head'])
