"""Packed projections, ordered attention and an explicit shared BF16 arena.

For the 320-wide Tree K8 or K12 with V2 or V4, and the matched two-head GQA.
Slots are serial and must stay on the constructing stream.
"""
import torch
import triton
import triton.language as tl
from .runtime_bf16 import mm, norm, _mm, _attn
from .graph_runtime import GraphRuntime, _read_tiles, _read_reduce, _rotate, _head, _stage

def pack_model(model,*,split=False):
    """Build a separate inference-only weight set. Pack on the CPU before serving."""
    c=model.config
    if model.training or c.heads!=10 or c.dim!=32 or c.layers!=8 or c.ff!=1024:
        raise ValueError('expected matched eval model')
    if split:
        if (c.method!='custom' or c.kv_heads!=5 or c.window!=32 or c.delta!=8 or
            c.parents!=(-1,0,0,1,1,2,2,3) or c.kr!=(0,)+(8,)*7 or
            (c.vp,c.vr) not in (((-1,0,0,0,0,2,2,3),(0,2,2,1,3,3,2,1)),
                                (c.parents,(0,2,2,1,3,3,2,1)),((-1,)+(0,)*7,(0,)+(2,)*7))):
            raise ValueError('expected the supported V tree')
    elif not ((c.method=='tree' and c.kv_heads==5 and c.delta in (8,12) and c.value_rank in (2,4) and c.window==32) or
            (c.method=='residual' and c.kv_heads==5 and c.delta==8 and c.value_rank==2 and c.window==32) or
            (c.method=='cla' and c.kv_heads==5 and c.window==32) or
            (c.method=='gqa' and c.kv_heads in (1,2,5) and c.window==0)):
        raise ValueError('unsupported KV configuration')
    params={k:v.detach().to(device='cpu',dtype=torch.bfloat16) for k,v in model.weights.items()}
    original=sum(t.numel() for t in params.values())
    for i,parent in enumerate(c.parents):
        a=f'l{i}_'
        fields=['q','key','value']+(['dk','dv'] if parent>=0 and c.method!='cla' else [])
        params[a+'packed']=torch.cat([params.pop(a+k) for k in fields],dim=1)
    assert sum(t.numel() for t in params.values())==original
    out=torch.nn.Module()
    out.config=c
    out.weights=torch.nn.ParameterDict({k:torch.nn.Parameter(t,requires_grad=False) for k,t in params.items()})
    return out.eval()

@triton.jit
def _project(X,W,Pos,Q,K,V,LK,LV,DK,DV,M,T,C,N:tl.constexpr,R:tl.constexpr,RV:tl.constexpr,
             OUT:tl.constexpr,CHILD:tl.constexpr,BN:tl.constexpr):
    # One dense multiplication. Scatter its BF16 results directly to the right banks.
    i=tl.program_id(0)*16+tl.arange(0,16)
    j=tl.program_id(1)*BN+tl.arange(0,BN)
    acc=tl.full((16,BN),0.,tl.float32)
    for s in range(10):
        k=s*32+tl.arange(0,32)
        x=tl.load(X+i[:,None]*320+k[None,:],i[:,None]<M,0.)
        w=tl.load(W+k[:,None]*OUT+j[None,:],j[None,:]<OUT,0.)
        acc=tl.dot(x,w,acc)
    y=acc.to(tl.bfloat16)
    b=i//T
    pos=tl.load(Pos)+i%T
    good=i[:,None]<M
    if tl.program_id(1)*BN<320:
        tl.store(Q+i[:,None]*320+j[None,:],y,good)
    else:
        a=j-320
        z=a-N*32
        if CHILD:
            slot=pos%32
            mask=good&((i%T)[:,None]>=T-32)
            il=(b*N*32+slot)[:,None]*32
            tl.store(LK+il+(a//32*1024+a%32)[None,:],y,mask&(a[None,:]<N*32))
            tl.store(LV+il+(z//32*1024+z%32)[None,:],y,mask&(z[None,:]>=0)&(z[None,:]<N*32))
            if T>1:
                tl.store(K+i[:,None]*N*32+a[None,:],y,good&(a[None,:]<N*32))
                tl.store(V+i[:,None]*N*32+z[None,:],y,good&(z[None,:]>=0)&(z[None,:]<N*32))
            if OUT>320+2*N*32:
                r=z-N*32
                u=r-N*R
                ix=(b*N*C+pos)[:,None]
                tl.store(DK+(ix+(r//R*C)[None,:])*R+(r%R)[None,:],y,
                         good&(r[None,:]>=0)&(r[None,:]<N*R))
                tl.store(DV+(ix+(u//RV*C)[None,:])*RV+(u%RV)[None,:],y,
                         good&(u[None,:]>=0)&(u[None,:]<N*RV))
        else:
            ix=(b*N*C+pos)[:,None]
            tl.store(K+(ix+(a//32*C)[None,:])*32+(a%32)[None,:],y,good&(a[None,:]<N*32))
            tl.store(V+(ix+(z//32*C)[None,:])*32+(z%32)[None,:],y,
                     good&(z[None,:]>=0)&(z[None,:]<N*32))

@triton.jit
def _ordered(Q,Keys,Values,Cos,Sin,Pos,O,N:tl.constexpr,C,LOCAL:tl.constexpr):
    # History is already reconstructed in independent 64-position tiles.
    # Avoid two V products except where a tile straddles the local boundary.
    h=tl.program_id(0)
    g=h//(10//N)
    d=tl.arange(0,32)
    i=tl.arange(0,16)
    pos=tl.load(Pos)
    q=tl.load(Q+h*32+i[:,None]*32+d[None,:],i[:,None]==0,0.)
    q=_rotate(q,Cos,Sin,pos+i,i==0,16)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    # Complete remote tiles need no bounds mask or local V contribution.
    full=tl.maximum(0,pos+1-(32 if LOCAL else 0))//64
    for a in tl.range(0,full,num_stages=4):
        j=a*64+tl.arange(0,64)
        ix=(g*C+j[:,None])*32+d[None,:]
        k=tl.load(Keys+ix)
        v=tl.load(Values+ix)
        score=tl.dot(q,tl.trans(k))*.1767766952966369
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    for a in tl.range(full,tl.cdiv(pos+1,64),num_stages=1):
        j=a*64+tl.arange(0,64)
        ix=(g*C+j[:,None])*32+d[None,:]
        # The final tile may overrun capacity. Mask unread slots as well.
        k=tl.load(Keys+ix,j[:,None]<=pos,0.)
        v=tl.load(Values+ix,j[:,None]<=pos,0.)
        score=tl.where(j[None,:]<=pos,tl.dot(q,tl.trans(k))*.1767766952966369,-float('inf'))
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))
        if LOCAL:
            near=(pos-j[None,:])<32
            acc=tl.dot(tl.where(near,p,0.).to(tl.bfloat16),v,acc)
            p=tl.where(near,0.,p)
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    tl.store(O+h*32+i[:,None]*32+d[None,:],acc/den[:,None],i[:,None]==0)

@triton.jit
def _attn_prompt(Q,K,V,LK,LV,O,T,S,L,H:tl.constexpr,N:tl.constexpr,W:tl.constexpr):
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
    # Prompt only (S=T=L). All 16 rows see complete older tiles.
    full=tl.maximum(0,tl.program_id(0)*16+1-W)//64
    for a in tl.range(0,full,num_stages=3):
        j=a*64+tl.arange(0,64)
        ix=(g*S+j[:,None])*32+d[None,:]
        k=tl.load(K+ix)
        v=tl.load(V+ix)
        score=tl.dot(q,tl.trans(k))*0.1767766952966369
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    for a in tl.range(full,tl.cdiv(tl.program_id(0)*16+16,64),num_stages=1):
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
        den=tl.fma(den,adj,tl.sum(p,1))
        if W>0:
            acc=tl.dot(tl.where(dist<W,p,0.).to(tl.bfloat16),lv,acc)
            p=tl.where(dist<W,0.,p)
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    tl.store(O+((h//H*T+i[:,None])*H+h%H)*32+d[None,:],acc/den[:,None],i[:,None]<T)

@triton.jit
def _mm_mul(X,W,Gate,M):
    i=tl.program_id(0)*16+tl.arange(0,16)
    j=tl.program_id(1)*64+tl.arange(0,64)
    acc=tl.full((16,64),0.,tl.float32)
    for t in range(10):
        k=t*32+tl.arange(0,32)
        x=tl.load(X+i[:,None]*320+k[None,:],i[:,None]<M,0.)
        w=tl.load(W+k[:,None]*1024+j[None,:])
        acc=tl.dot(x,w,acc)
    ix=i[:,None]*1024+j[None,:]
    gate=tl.load(Gate+ix,i[:,None]<M,0.)
    tl.store(Gate+ix,gate.to(tl.float32)*acc.to(tl.bfloat16).to(tl.float32),i[:,None]<M)

class PackedRuntime(GraphRuntime):
    """Owns prefill/decode graphs and a single request's global and local KV."""
    def __init__(self,model,batch,prompt,steps,mode='arena'):
        if 'l0_packed' not in model.weights:raise ValueError('call pack_model before creating the slot')
        if mode not in ('packed','ordered','arena','compact'):raise ValueError('bad mode')
        super().__init__(model,batch,prompt,steps,'prealloc')
        self.stream=torch.cuda.current_stream()
        self.mode=mode
        self.variant='hybrid'
        self.arena=None
        if mode in ('arena','compact'):
            # Temporal aliases are used only on one stream. Persistent caches and
            # output logits never alias these temporary vectors.
            size=max((1600 if mode=="compact" else 2048)*batch*prompt,2*self.c.kv_heads*32*batch*self.cap+640*batch)
            self.arena=self.p['emb'].new_empty(size)
        self._capture()

    def _buf(self,*shape):
        if self.arena is None:return self.p['emb'].new_empty(shape)
        import math
        n=math.prod(shape)
        start=self.cursor
        self.cursor+=n
        if self.cursor>self.arena.numel():raise RuntimeError('arena capacity')
        return self.arena[start:self.cursor].view(shape)

    def _layer(self,x,i):
        self.cursor=0
        b,t,_=x.shape
        c,n=self.c,self.c.kv_heads
        a=f'l{i}_'
        path=self.paths[i]
        edges=path+(-1,)*(3-len(path))
        z=norm(x,self.p[a+'norm'])
        q=self._buf(b,t,320)
        k,v=(s[0 if self.tree else i] for s in self.global_kv)
        if path:
            ring=tuple(h[i-1] for h in self.local)
            pair=tuple(self._buf(b,t,n*32) for _ in range(2)) if t>1 else ring
            args=(*pair,*ring,self.delta[0][i-1],self.delta[1][i-1])
        else:
            args=(k,v,k,v,k,v)
        w=self.p[a+'packed']
        bn=64
        _project[(triton.cdiv(b*t,16),triton.cdiv(w.shape[1],bn))](z,w,self.pos,q,*args,
            b*t,t,self.cap,n,c.delta,self.rv,w.shape[1],bool(path),bn,num_warps=2)
        del z
        args=(*self.delta,*self.up) if path else (k,)*4
        if t==1:
            keys=self._buf(b,n,self.cap,32)
            vals=self._buf(b,n,self.cap,32)
            _read_tiles[(triton.cdiv(self.cap,64),b*n)](k,v,*args,*(ring if path else (k,v)),
                self.cos,self.sin,self.pos,keys,vals,b,n,self.cap,*edges,c.delta,self.rv,
                num_warps=2,num_stages=1,enable_fp_fusion=False)
            result=self._buf(b,1,320)
            op=_read_reduce if self.mode=='packed' else _ordered
            op[(b*10,)](q,keys,vals,self.cos,self.sin,self.pos,result,n,self.cap,bool(path),
                         num_warps=2,num_stages=2,enable_fp_fusion=False)
        else:
            keys=self._buf(b,n,t,32)
            vals=self._buf(b,n,t,32)
            _stage[(triton.cdiv(t,64),b*n)](k,v,*args,self.cos,self.sin,keys,vals,b,t,n,
                    self.cap,*edges,c.delta,self.rv,num_warps=2,enable_fp_fusion=False)
            def heads(h,r,rotate):
                y=self._buf(b,r,t,32)
                _head[(triton.cdiv(t,32),b*r)](h,self.cos,self.sin,y,t,r,rotate,
                                                num_warps=2,enable_fp_fusion=False)
                return y
            qr=heads(q,10,True)
            loc=(heads(pair[0],n,True),heads(pair[1],n,False)) if path else (keys,vals)
            # After Q rotation the raw Q slot may hold the attention result.
            att=q.view(b,10,t,32)
            op=_attn_prompt if self.mode=="compact" else _attn
            op[(triton.cdiv(t,16),b*10)](qr,keys,vals,*loc,att,t,t,t,10,n,32 if path else 0,num_warps=2,enable_fp_fusion=self.mode!="compact")
            result=q if self.mode=="compact" else att.transpose(1,2).reshape(b,t,320)
        y=mm(result,self.p[a+'out'])
        return x.add_(y) if self.mode=='compact' else x+y

    def _forward(self,ids):
        x=self.p['emb'][ids]
        for i in range(8):
            x=self._layer(x,i)
            a=f'l{i}_'
            f=norm(x,self.p[a+'ff_norm'])
            self.cursor=0
            gate=self._buf(*x.shape[:2],1024)
            if self.mode=='compact':
                grid=(triton.cdiv(x.numel()//320,16),16)
                _mm[(*grid,1)](f,self.p[a+'gate'],gate,x.numel()//320,
                                320,1024,1,1024,1,32,64,num_warps=2)
                torch.nn.functional.silu(gate,inplace=True)
                _mm_mul[grid](f,self.p[a+'expand'],gate,x.numel()//320,num_warps=2)
                del f
                x.add_(mm(gate,self.p[a+'down']))
                del gate
                continue
            expand=self._buf(*x.shape[:2],1024)
            for key,target in (('gate',gate),('expand',expand)):
                _mm[(triton.cdiv(x.numel()//320,16),16,1)](f,self.p[a+key],target,x.numel()//320,
                    320,1024,1,1024,1,32,64,num_warps=2)
            del f
            torch.nn.functional.silu(gate,inplace=True)
            gate.mul_(expand)
            del expand
            x=x+mm(gate,self.p[a+'down'])
            del gate
        self.pos.add_(ids.shape[1])
        return mm(norm(x[:,-1:],self.p['final_norm']),self.p['emb'].T)

    def _run(self,ids,index):
        if torch.cuda.current_stream()!=self.stream:raise RuntimeError('one stream per slot')
        return super()._run(ids,index)
