"""CUDA inference for the seven matched models. No changes to training.
All GEMMs use a fixed reduction order. Attention visits fixed absolute KV
tiles, with local replacements in the same softmax as remote positions.
"""
import numpy as np
import torch
import triton
import triton.language as tl
from .native_tree import TreeCache

@triton.jit
def _mm(X,W,Y,M, K:tl.constexpr,N:tl.constexpr,G:tl.constexpr,
        S0:tl.constexpr,S1:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr):
    # X [batch*groups,M,K], W [groups,K,N] possibly transposed
    b=tl.program_id(2)
    i=tl.program_id(0)*16+tl.arange(0,16)
    j=tl.program_id(1)*BN+tl.arange(0,BN)
    acc=tl.full((16,BN),0.,tl.float32)
    for t in range(tl.cdiv(K,BK)):
        l=t*BK+tl.arange(0,BK)
        x=tl.load(X+(b*M+i[:,None])*K+l[None,:],(i[:,None]<M)&(l[None,:]<K),0.)
        w=tl.load(W+b%G*K*N+l[:,None]*S0+j[None,:]*S1,(l[:,None]<K)&(j[None,:]<N),0.)
        acc=tl.dot(x,w,acc)
    tl.store(Y+(b*M+i[:,None])*N+j[None,:],acc,(i[:,None]<M)&(j[None,:]<N))

def mm(x,w):
    x=x.contiguous()
    k,n=w.shape[-2:]
    g=w.shape[0] if w.ndim==3 else 1
    m=x.shape[-2] if w.ndim==3 else x.numel()//k
    b=x.numel()//(m*k)
    assert x.shape[-1]==k and b%g==0
    out=x.new_empty((*x.shape[:-1],n))
    bn=32 if n<=32 else 64
    _mm[(triton.cdiv(m,16),triton.cdiv(n,bn),b)](x,w,out,m,k,n,g,*w.stride()[-2:],
                                                   16 if k<=16 else 32,bn,num_warps=2)
    return out

@triton.jit
def _norm(X,G,Y,D:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,512)
    z=tl.load(X+row*D+j,j<D,0.).to(tl.float32)
    g=tl.load(G+j,j<D,0.).to(tl.float32)
    inv=tl.rsqrt(tl.sum(z*z,0)/D+1e-5)
    tl.store(Y+row*D+j,z*inv*g,j<D)

def norm(x,w):
    x=x.contiguous()
    y=torch.empty_like(x)
    _norm[(x.numel()//x.shape[-1],)](x,w,y,x.shape[-1])
    return y

@triton.jit
def _attn(Q,K,V,LK,LV,O,T,S,L,H:tl.constexpr,N:tl.constexpr,W:tl.constexpr):
    # All inputs [B,heads,time,32]. No repeated K/V for grouped heads.
    h=tl.program_id(1)
    g=h//(H//N)
    i=tl.program_id(0)*16+tl.arange(0,16)
    d=tl.arange(0,32)
    pos=S-T+i
    q=tl.load(Q+((h*T+i[:,None])*32+d[None,:]),i[:,None]<T,0.)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    # Compute the earlier and recent contributions to a shared normalization.
    for a in range(0,tl.cdiv(S-T+tl.program_id(0)*16+16,64)):
        j=a*64+tl.arange(0,64)
        ix=(g*S+j[:,None])*32+d[None,:]
        k=tl.load(K+ix,j[:,None]<S,0.)
        v=tl.load(V+ix,j[:,None]<S,0.)
        score=tl.dot(q,tl.trans(k))
        dist=pos[:,None]-j[None,:]
        if W>0:
            l=j-(S-L)
            il=(g*L+l[:,None])*32+d[None,:]
            ok=(l[:,None]>=0)&(l[:,None]<L)
            lk=tl.load(LK+il,ok,0.)
            lv=tl.load(LV+il,ok,0.)
            score=tl.where(dist<W,tl.dot(q,tl.trans(lk)),score)
        score=tl.where((dist>=0)&(j[None,:]<S),score*0.1767766952966369,-float('inf'))
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=den*adj+tl.sum(p,1)
        if W>0:
            acc=tl.dot(tl.where(dist<W,p,0.).to(tl.bfloat16),lv,acc)
            p=tl.where(dist<W,0.,p)
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    tl.store(O+(h*T+i[:,None])*32+d[None,:],acc/den[:,None],i[:,None]<T)

def attention(q,k,v,local):
    b,h,t,d=q.shape
    n,s=k.shape[1:3]
    q,k,v=(a.contiguous() for a in (q,k,v))
    lk,lv=(a.contiguous() for a in local) if local else (k,v)
    o=torch.empty_like(q)
    _attn[(triton.cdiv(t,16),b*h)](q,k,v,lk,lv,o,t,s,lk.shape[2],h,n,32 if local else 0,num_warps=2)
    return o

class BF16Runtime:
    """Use one fresh cache per request. Only the matched Phase 3 architectures."""
    def __init__(self,model,capacity=4096):
        c=model.config
        p=model.weights
        if model.training or any(t.dtype!=torch.bfloat16 or not t.is_cuda for t in p.values()):
            raise ValueError('expected a CUDA BF16 eval model')
        if not (c.width==320 and c.dim==32 and c.method in ('gqa','cla','residual','tree','star','custom')
                and not c.is_rolling and c.tie_embeddings and c.window in (0,32)):
            raise ValueError('unsupported configuration')
        self.config,self.p,self.capacity=c,p,capacity
        angles=np.arange(capacity)[:,None]*c.theta**(-np.arange(16,dtype=np.float64)/16)
        self.cos,self.sin=[torch.as_tensor(f(angles),dtype=torch.bfloat16,device=p['emb'].device)
                           for f in (np.cos,np.sin)]
        self.vparents=getattr(c,'vp',c.parents)
        if hasattr(c,'vr') and min(c.vr[1:])<1:
            raise ValueError('BF16 cache requires positive child ranks')
        self.last_use=[max([j]+[i for i,(k,v) in enumerate(zip(c.parents,self.vparents))
                               if k==j or v==j]) for j in range(c.layers)]

    @torch.inference_mode()
    def __call__(self,ids,cache=None,*,last=False):
        c,P=self.config,self.p
        b,t=ids.shape
        if torch.is_autocast_enabled() or ids.device!=P['emb'].device or torch.cuda.current_device()!=ids.device.index:
            raise ValueError('select the model device, disable autocast')
        if cache is not None:
            if cache.config!=c or cache.batch not in (None,b) or (cache.length and getattr(cache,'owner',None) is not self):
                raise ValueError('incompatible cache')
            cache.owner=self
            cache.batch=b
        past=cache.length if cache else 0
        end=past+t
        if not t or end>self.capacity: raise ValueError('bad sequence length')
        x=P['emb'][ids]
        def rot(z):
            co,si=self.cos[end-z.shape[2]:end],self.sin[end-z.shape[2]:end]
            a,b=z.chunk(2,-1)
            return torch.cat((a*co-b*si,a*si+b*co),-1)
        def split(s,h):
            return mm(z,P[key+s]).view(b,t,h,-1).transpose(1,2).contiguous()
        def join(old,new):
            return new if old is None else tuple(torch.cat((a,v),2) for a,v in zip(old,new))
        path={}
        for i,parent in enumerate(c.parents):
            key=f'l{i}_'
            z=norm(x,P[key+'norm'])
            q=rot(split('q',c.heads))
            local=None
            if parent<0 or c.window:
                own=(split('key',c.kv_heads),split('value',c.kv_heads))
                if parent>=0:
                    local=own
                    if cache:
                        local=join(cache.local_kv[i],own)
                        cache.local_kv[i]=tuple(a[:,:,-31:].clone(memory_format=torch.contiguous_format) for a in local)
                    local=(rot(local[0]),local[1])
            if parent<0:
                rep=join(cache.global_kv[i],own) if cache else own
                if cache:cache.global_kv[i]=rep
            elif c.method=='cla':
                rep=path[parent]
                if cache and cache.mode=='materialized':
                    cache.global_kv[i]=tuple(a.clone() for a in rep)
            else:
                delta=split('dk',c.kv_heads),split('dv',c.kv_heads)
                compact=cache is not None and cache.mode=='compact'
                if compact:
                    delta=join(cache.global_kv[i],delta)
                    cache.global_kv[i]=delta
                base=path[parent][0],path[self.vparents[i]][1]
                rep=tuple(v[:,:,-u.shape[2]:]+mm(u,P[key+'u'+name])
                          for v,u,name in zip(base,delta,'kv'))
                if cache and not compact:
                    rep=join(cache.global_kv[i],rep)
                    cache.global_kv[i]=rep
                del base,delta
            if self.last_use[i]>i:path[i]=rep
            for j in {parent,self.vparents[i]}:
                if j>=0 and self.last_use[j]==i:del path[j]
            a=attention(q,rot(rep[0]),rep[1],local)
            x=x+mm(a.transpose(1,2).reshape(b,t,c.width),P[key+'out'])
            f=norm(x,P[key+'ff_norm'])
            x=x+mm(torch.nn.functional.silu(mm(f,P[key+'gate']))*mm(f,P[key+'expand']),P[key+'down'])
        if cache:cache.length=end
        return mm(norm(x[:,-1:] if last else x,P['final_norm']),P['emb'].T)
