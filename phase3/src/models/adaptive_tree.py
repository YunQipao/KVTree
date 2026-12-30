"""Fixed per-edge ranks and K/V parents. Training and full-sequence scoring."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from .native_tree import TreeConfig, init_arrays, ops


@dataclass(frozen=True)
class AdaptiveConfig(TreeConfig):
    vp: tuple = ()
    kr: tuple = ()
    vr: tuple = ()

    def validate(self):
        super().validate()
        if self.method != 'custom' or self.window <= 0 or self.rolling:
            raise ValueError('requires custom parents and local window')
        if not all(len(a)==self.layers for a in (self.vp,self.kr,self.vr)):
            raise ValueError('invalid edge vector')
        for i,(k,v,r,s) in enumerate(zip(self.parents,self.vp,self.kr,self.vr)):
            if not -1<=v<i or (k<0)!=(v<0):
                raise ValueError('parents must precede children with shared root locations')
            if not (r==s==0 if k<0 else 1<=r<=self.dim and 0<=s<=self.dim):
                raise ValueError('invalid ranks')
        return self

    def shapes(self):
        shapes=super().shapes()
        for i,p in enumerate(self.parents):
            if p<0:continue
            for key,r in (('k',self.kr[i]),('v',self.vr[i])):
                a,b=f'l{i}_d{key}',f'l{i}_u{key}'
                if r:
                    shapes[a]=(self.width,self.kv_heads*r)
                    shapes[b]=(self.kv_heads,r,self.dim)
                else:
                    del shapes[a],shapes[b]
        return shapes

    def expected_cache(self,tokens,batch,itemsize,mode='compact'):
        total=super().expected_cache(tokens,batch,itemsize,mode)
        if mode=='compact':
            change=sum(self.kr)+sum(self.vr)-2*self.delta*sum(j>=0 for j in self.parents)
            total+=tokens*batch*itemsize*self.kv_heads*change
        return total


class AdaptiveLM(nn.Module):
    def __init__(self,c,seed):
        super().__init__()
        self.config=c.validate()
        arrays=init_arrays(c,seed)
        for key,ranks in [('k',c.kr),('v',c.vr)]:
            for i,r in enumerate(ranks):
                if not r or r==c.delta:continue
                name=f'l{i}_u{key}'
                rng=np.random.default_rng(int.from_bytes(sha256(f'{seed}:{name}'.encode()).digest()[:8],'little'))
                arrays[name]=rng.normal(0,r**-.5,arrays[name].shape).astype(np.float32)
        self.weights=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v)) for k,v in arrays.items()})

    def forward(self,x,backend=ops):
        c,P=self.config,self.weights
        b,t=x.shape
        pos=np.arange(t)
        dist=pos[:,None]-pos[None,:]
        d=c.dim
        angles=pos[:,None]*c.theta**(-np.arange(d//2,dtype=np.float64)/(d//2))
        def rotate(z):
            co,si=backend.const(np.cos(angles),z),backend.const(np.sin(angles),z)
            left,right=z.chunk(2,-1)
            return torch.cat((left*co-right*si,left*si+right*co),-1)
        def norm(z,g):return z*(z.square().mean(-1,True)+1e-5)**(-.5)*g
        def split(z,r):return z.reshape(b,t,-1,r).transpose(1,2)
        x=backend.embed(P['emb'],x)
        ks,vs=[],[]
        for i,(p,j) in enumerate(zip(c.parents,c.vp)):
            a=f'l{i}_'
            z=norm(x,P[a+'norm'])
            q=rotate(split(z@P[a+'q'],d))
            lk,lv=[split(z@P[a+s],d) for s in ('key','value')]
            def edge(parent,s,r):
                if not r:return parent
                return parent+split(z@P[a+'d'+s],r)@P[a+'u'+s][None,...]
            if p<0:
                ks.append(lk)
                vs.append(lv)
                k,v,mask=rotate(lk),lv,dist>=0
            else:
                ks.append(edge(ks[p],'k',c.kr[i]))
                vs.append(edge(vs[j],'v',c.vr[i]))
                k=torch.cat((rotate(ks[i]),rotate(lk)),-2)
                v=torch.cat((vs[i],lv),-2)
                mask=np.concatenate((dist>=c.window,(dist>=0)&(dist<c.window)),-1)
            att=backend.attention(q,k.repeat_interleave(c.heads//c.kv_heads,1),
                                  v.repeat_interleave(c.heads//c.kv_heads,1),mask,d)
            x=x+att.transpose(1,2).reshape(b,t,c.width)@P[a+'out']
            f=norm(x,P[a+'ff_norm'])
            x=x+(backend.silu(f@P[a+'gate'])*(f@P[a+'expand']))@P[a+'down']
        return norm(x,P['final_norm'])@(P['emb'].T if c.tie_embeddings else P['lm_head'])
