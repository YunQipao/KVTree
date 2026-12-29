"""Split ranks for single-root residual, tree and star. Preserve the frozen core."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from .native_tree import TreeConfig, ops
from .native_tree_core import init_arrays


@dataclass(frozen=True)
class KVConfig(TreeConfig):
    # delta is the K rank, inherited for compatibility with saved training configs.
    value_rank: int = 8

    def validate(self):
        super().validate()
        if self.method not in ('residual','tree','star') or self.is_rolling:
            raise ValueError('split ranks require single-root additive deltas')
        if not 1 <= self.value_rank <= self.dim:
            raise ValueError('invalid V rank')
        return self

    def shapes(self):
        shapes=super().shapes()
        for i in range(1,self.layers):
            shapes[f'l{i}_dv']=(self.width,self.kv_heads*self.value_rank)
            shapes[f'l{i}_uv']=(self.kv_heads,self.value_rank,self.dim)
        return shapes

    def expected_cache(self,tokens,batch,itemsize,mode='compact'):
        total=super().expected_cache(tokens,batch,itemsize,mode)
        if mode=='compact':
            total+=tokens*batch*itemsize*self.kv_heads*(self.layers-1)*(self.value_rank-self.delta)
        return total


class KVTreeLM(nn.Module):
    def __init__(self,c,seed=0):
        super().__init__()
        self.config=c.validate()
        arrays=init_arrays(c,seed)
        if c.delta!=c.value_rank:
            # init_arrays uses delta for both up projections. Match the V fan-in.
            for i in range(1,c.layers):
                key=f'l{i}_uv'
                rng=np.random.default_rng(int.from_bytes(sha256(f'{seed}:{key}'.encode()).digest()[:8],'little'))
                arrays[key]=rng.normal(0,c.value_rank**-.5,arrays[key].shape).astype(np.float32)
        self.weights=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v)) for k,v in arrays.items()})

    def forward(self,ids,cache=None):
        if cache is not None and torch.is_grad_enabled():
            raise ValueError('cache inference only')
        return forward(self.config,self.weights,ops,ids,cache)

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
    x=ops.embed(P['emb'],ids); path=[]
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
        z=norm(x,P[a+'norm'])
        qraw=split(z@P[a+'q'],h,d)
        q=rotate(qraw,positions)
        own=(split(z@P[a+'key'],n,d),split(z@P[a+'value'],n,d)) if a+'key' in P else None
        if p<0:
            rep=own
            if cache is not None:
                rep=join(cache.global_kv[i],rep); cache.global_kv[i]=rep
        else:
            delta=(split(z@P[a+'dk'],n,r),split(z@P[a+'dv'],n,c.value_rank))
            compact=cache is not None and cache.mode=='compact'
            if compact:
                delta=join(cache.global_kv[i],delta)
                cache.global_kv[i]=delta
            parent=path[p] if compact or cache is None else tuple(v[...,-T:,:] for v in path[p])
            rep=tuple(v+u@P[a+'u'+name][None,...] for v,u,name in zip(parent,delta,('k','v')))
            if cache is not None and not compact:
                rep=join(cache.global_kv[i],rep)
                cache.global_kv[i]=rep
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
