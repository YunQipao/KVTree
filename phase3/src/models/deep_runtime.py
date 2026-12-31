"""Decode experiments with grouped queries and explicit slot-owned graph memory."""
import torch
import triton
import triton.language as tl
from .graph_runtime import GraphRuntime,_vpath,_rotate,_add,_stage,_head,_read_tiles
from .fast_runtime import PackedRuntime,_project,_attn_prompt,_ordered,_mm_mul
from .runtime_bf16 import _mm,_norm

@triton.jit
def _decode_block(Q,K,V,DK,DV,UK,UV,LK,LV,Cos,Sin,Pos,O,S,Y,
                  B,N:tl.constexpr,C,TILES,A:tl.constexpr,
                  E:tl.constexpr,F:tl.constexpr,MODE:tl.constexpr,GROUP:tl.constexpr,RV:tl.constexpr,
                  O1:tl.constexpr=0,R1:tl.constexpr=0,O2:tl.constexpr=0,R2:tl.constexpr=0,
                  O3:tl.constexpr=0,R3:tl.constexpr=0,DEPTH:tl.constexpr=3):
    # MODE 0 keeps the complete scan in one CTA. MODE 1 emits ordered scores
    # and one V tile per KV group. MODE 2 emits a local softmax state.
    h0=tl.program_id(1)*GROUP
    g=h0//(10//N)
    i=tl.arange(0,16)
    d=tl.arange(0,32)
    pos=tl.load(Pos)
    h=h0+i
    live=i<GROUP
    q=tl.load(Q+h[:,None]*32+d[None,:],live[:,None],0.)
    q=_rotate(q,Cos,Sin,pos+i*0,live,16)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    start=tl.program_id(0)
    stop=tl.cdiv(pos+1,64) if MODE==0 else start+1
    for a in tl.range(start,stop,num_stages=1):
        j=a*64+tl.arange(0,64)
        ok=j<=pos
        ix=(g*C+j[:,None])*32+d[None,:]
        k=tl.load(K+ix,ok[:,None],0.)
        v=tl.load(V+ix,ok[:,None],0.)
        if A>=0:
            k=_add(k,DK,UK,j,ok,g,A,B,N,C,8)
            if R1>0:
                v=_vpath(v,DV,UV,j,ok,g,B,N,C,O1,R1,O2,R2,O3,R3)
            else:
                v=_add(v,DV,UV,j,ok,g,A,B,N,C,RV)
            if E>=0:
                k=_add(k,DK,UK,j,ok,g,E,B,N,C,8)
                if R1==0:
                    v=_add(v,DV,UV,j,ok,g,E,B,N,C,RV)
            if F>=0:
                k=_add(k,DK,UK,j,ok,g,F,B,N,C,8)
                if R1==0:
                    v=_add(v,DV,UV,j,ok,g,F,B,N,C,RV)
            for edge in tl.static_range(3,DEPTH):
                k=_add(k,DK,UK,j,ok,g,edge,B,N,C,8)
                v=_add(v,DV,UV,j,ok,g,edge,B,N,C,RV)
        if A>=0 or A==-2:
            il=(g*32+j[:,None]%32)*32+d[None,:]
            near=(pos-j)<32
            k=tl.where(near[:,None],tl.load(LK+il,(ok&near)[:,None],0.),k)
            v=tl.where(near[:,None],tl.load(LV+il,(ok&near)[:,None],0.),v)
        k=_rotate(k,Cos,Sin,j,ok,64)
        raw=tl.dot(q,tl.trans(k))*.1767766952966369
        score=tl.where(ok[None,:],raw,-float('inf'))
        if MODE==1:
            tl.store(S+h[:,None]*(TILES*64)+j[None,:],score,live[:,None])
            tl.store(Y+(g*(TILES*64)+j[:,None])*32+d[None,:],v)
        else:
            top=tl.maximum(mx,tl.max(score,1))
            # Inactive tail CTAs are excluded by the reducer.
            safe=tl.where(a*64<=pos,top,0.)
            p=tl.exp(score-safe[:,None])
            adj=tl.exp(mx-safe)
            acc=acc*adj[:,None]
            den=tl.fma(den,adj,tl.sum(p,1))
            if A>=0:
                acc=tl.dot(tl.where(near[None,:],p,0.).to(tl.bfloat16),v,acc)
                p=tl.where(near[None,:],0.,p)
            acc=tl.dot(p.to(tl.bfloat16),v,acc)
            mx=top
    if MODE==0:
        tl.store(O+h[:,None]*32+d[None,:],acc/den[:,None],live[:,None])
    if MODE==2:
        off=h*TILES+start
        tl.store(S+off*2,mx,live)
        tl.store(S+off*2+1,den,live)
        tl.store(Y+off[:,None]*32+d[None,:],acc,live[:,None])

@triton.jit
def _finish_ordered(S,Y,Pos,O,TILES,N:tl.constexpr,LOCAL:tl.constexpr):
    h=tl.program_id(0)
    g=h//(10//N)
    i=tl.arange(0,16)
    d=tl.arange(0,32)
    pos=tl.load(Pos)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    for a in tl.range(0,tl.cdiv(pos+1,64),num_stages=3):
        j=a*64+tl.arange(0,64)
        v=tl.load(Y+(g*(TILES*64)+j[:,None])*32+d[None,:])
        score=tl.load(S+(h+i[:,None])*(TILES*64)+j[None,:],i[:,None]==0,0.)
        # Give the reduction the MMA layout used by the reference QK product.
        # This neutral accumulator transform keeps the original summation order.
        zero=tl.full((16,16),0.,tl.bfloat16)
        score=tl.dot(zero,tl.full((16,64),0.,tl.bfloat16),score)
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
    tl.store(O+(h+i[:,None])*32+d[None,:],acc/den[:,None],i[:,None]==0)

@triton.jit
def _finish_group(S,Y,Pos,O,TILES,N:tl.constexpr,LOCAL:tl.constexpr):
    g=tl.program_id(0)
    h=g*(10//N)
    i=tl.arange(0,16)
    d=tl.arange(0,32)
    pos=tl.load(Pos)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    full=tl.maximum(0,pos+1-(32 if LOCAL else 0))//64
    for a in tl.range(0,full,num_stages=4):
        j=a*64+tl.arange(0,64)
        v=tl.load(Y+(g*(TILES*64)+j[:,None])*32+d[None,:])
        score=tl.load(S+(h+i[:,None])*(TILES*64)+j[None,:],i[:,None]<(10//N),0.)
        # Give the reduction the MMA layout used by the reference QK product.
        # This neutral accumulator transform keeps the original summation order.
        zero=tl.full((16,16),0.,tl.bfloat16)
        score=tl.dot(zero,tl.full((16,64),0.,tl.bfloat16),score)
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    for a in tl.range(full,tl.cdiv(pos+1,64),num_stages=1):
        j=a*64+tl.arange(0,64)
        v=tl.load(Y+(g*(TILES*64)+j[:,None])*32+d[None,:])
        score=tl.load(S+(h+i[:,None])*(TILES*64)+j[None,:],i[:,None]<(10//N),0.)
        # Give the reduction the MMA layout used by the reference QK product.
        # This neutral accumulator transform keeps the original summation order.
        zero=tl.full((16,16),0.,tl.bfloat16)
        score=tl.dot(zero,tl.full((16,64),0.,tl.bfloat16),score)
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
    tl.store(O+(h+i[:,None])*32+d[None,:],acc/den[:,None],i[:,None]<(10//N))

@triton.jit
def _merge_parts(S,Y,Pos,O,TILES,P:tl.constexpr):
    h=tl.program_id(0)
    a=tl.arange(0,P)
    d=tl.arange(0,32)
    ok=a*64<=tl.load(Pos)
    ix=h*TILES+a
    top=tl.load(S+ix*2,ok,-float('inf'))
    den=tl.load(S+ix*2+1,ok,0.)
    acc=tl.load(Y+ix[:,None]*32+d[None,:],ok[:,None],0.)
    scale=tl.exp(top-tl.max(top,0))
    out=tl.sum(acc*scale[:,None],0)/tl.sum(den*scale,0)
    tl.store(O+h*32+d,out)

@triton.jit
def _residual_mm(X,W,Y,M, K:tl.constexpr,N:tl.constexpr,G:tl.constexpr,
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
    dst=Y+(b*M+i[:,None])*N+j[None,:]
    ok=(i[:,None]<M)&(j[None,:]<N)
    tl.store(dst,tl.load(dst,ok,0.)+acc.to(tl.bfloat16),ok)

class DeepRuntime(PackedRuntime):
    """One serial graph slot. Returned logits are borrowed until the next call."""
    def __init__(self,model,batch,prompt,steps,mode='tiles'):
        if mode not in ('pool','solo','group','tiles','split','relay'):raise ValueError('mode')
        if 'l0_packed' not in model.weights:raise ValueError('pack weights before capture')
        self.allow_cla=mode=='relay'
        self.chain_enabled=model.config.method=='residual'
        if self.chain_enabled and (mode!='relay' or tuple(model.config.parents)!=tuple(range(-1,7))):
            raise ValueError('Chain requires ordered relay')
        self.split=model.config.method=='custom'
        if self.split and mode!='relay':raise ValueError('independent V requires relay')
        GraphRuntime.__init__(self,model,batch,prompt,steps,'prealloc',split=self.split)
        if self.tree and self.c.delta!=8:raise ValueError('requires K8 with V2 or V4')
        self.stream=torch.cuda.current_stream()
        self.variant='hybrid'
        self.mode=mode
        # Allocate all layer scratch once, outside both graph-private pools.
        # Capture never aliases model KV, slot inputs, or returned logits with scratch.
        tiles=triton.cdiv(self.cap,64)
        n=self.c.kv_heads
        need={'pool':n*64*self.cap,'tiles':tiles*64*(20+32*n),
              'relay':tiles*64*(20+32*n),'split':tiles*680,'solo':0,'group':0}[mode]
        size=batch*max((1344 if mode=='relay' else 1600)*prompt,640+need)
        new=self.p['emb'].new_empty
        self.arena=new(size)
        self.residual=new((batch*prompt,320))
        self.logits=new((batch,1,self.c.vocab))
        self._capture()

    def _decode(self,q,k,v,args,ring,edges,b,n):
        vpath=self.vpaths[max(edges)+1] if self.split else (0,)*6
        c=self.cap
        tiles=triton.cdiv(c,64)
        result=self._buf(b,1,320)
        local=edges[0]!=-1
        if self.mode=='pool':
            keys=self._buf(b,n,c,32)
            vals=self._buf(b,n,c,32)
            _read_tiles[(tiles,b*n)](k,v,*args,*ring,self.cos,self.sin,self.pos,keys,vals,
                b,n,c,*edges,8,self.rv,num_warps=2,num_stages=1,enable_fp_fusion=False)
            _ordered[(b*10,)](q,keys,vals,self.cos,self.sin,self.pos,result,n,c,local,
                num_warps=2,num_stages=2,enable_fp_fusion=False)
            return result
        group=1 if self.mode=='solo' else 10//n
        mode={'solo':0,'group':0,'tiles':1,'relay':1,'split':2}[self.mode]
        if mode==1:
            scores=self._buf(b,10,tiles,128).view(torch.float32)
            values=self._buf(b,n,tiles,64,32)
        elif mode==2:
            scores=self._buf(b,10,tiles,4).view(torch.float32)
            values=self._buf(b,10,tiles,64).view(torch.float32)
        else:
            scores=values=result
        _decode_block[(tiles if mode else 1,b*10//group)](q,k,v,*args,*ring,
            self.cos,self.sin,self.pos,result,scores,values,b,n,c,tiles,*edges[:3],mode,group,self.rv,*vpath,len(edges),
            num_warps=2,num_stages=1,enable_fp_fusion=False)
        if mode==1:
            op=_finish_group if self.mode=='relay' else _finish_ordered
            op[(b*n if self.mode=='relay' else b*10,)](scores,values,self.pos,result,tiles,n,local,
                num_warps=2,enable_fp_fusion=False)
        if mode==2:
            _merge_parts[(b*10,)](scores,values,self.pos,result,tiles,triton.next_power_of_2(tiles),
                num_warps=2,enable_fp_fusion=False)
        return result

    def _layer(self,x,i):
        self.cursor=0
        b,t,_=x.shape
        c,n=self.c,self.c.kv_heads
        a=f'l{i}_'
        path=self.paths[i]
        vpath=self.vpaths[i] if self.split else (0,)*6
        vr=c.vr[i] if self.split and path else self.rv
        edges=(-2,-1,-1) if self.cla and path else path+(-1,)*(3-len(path))
        self.cursor=(640 if path and t>1 else 320)*b*t
        z=self._buf(b,t,320)
        _norm[(b*t,)](x,self.p[a+'norm'],z,320)
        self.cursor=0
        q=self._buf(b,t,320)
        k,v=(s[0 if self.tree else i//2 if self.cla else i] for s in self.global_kv)
        if path:
            ring=tuple(h[i//2 if self.cla else i-1] for h in self.local)
            pair=tuple(self._buf(b,t,n*32) for _ in range(2)) if t>1 else ring
            args=(*pair,*ring,k,v) if self.cla else (*pair,*ring,self.delta[0][i-1],self.vbanks[i-1] if self.split else self.delta[1][i-1])
        else:
            args=(k,v,k,v,k,v)
        w=self.p[a+'packed']
        bn=64
        _project[(triton.cdiv(b*t,16),triton.cdiv(w.shape[1],bn))](z,w,self.pos,q,*args,
            b*t,t,self.cap,n,c.delta,vr,w.shape[1],bool(path),bn,num_warps=2)
        del z
        args=(*self.delta,*self.up) if path and not self.cla else (k,)*4
        if t==1:
            result=self._decode(q,k,v,args,ring if path else (k,v),edges,b,n)
        else:
            keys=self._buf(b,n,t,32)
            vals=self._buf(b,n,t,32)
            _stage[(triton.cdiv(t,64),b*n)](k,v,*args,self.cos,self.sin,keys,vals,b,t,n,
                    self.cap,*edges[:3],c.delta,self.rv,*vpath,len(edges),num_warps=2,enable_fp_fusion=False)
            def heads(h,r,rotate):
                y=self._buf(b,r,t,32)
                _head[(triton.cdiv(t,32),b*r)](h,self.cos,self.sin,y,t,r,rotate,
                                                num_warps=2,enable_fp_fusion=False)
                return y
            qr=heads(q,10,True)
            # The rotated Q copy is complete. Recycle its source for local K,V.
            reuse=self.mode=='relay' and path
            if reuse:self.cursor=0
            loc=(heads(pair[0],n,True),heads(pair[1],n,False)) if path else (keys,vals)
            # After Q rotation the raw Q slot may hold the attention result.
            if reuse:
                # Both local projections were consumed. Their combined 320
                # channels can now hold the contiguous attention result.
                q=self._buf(b,t,320)
            att=q.view(b,10,t,32)
            op=_attn_prompt
            op[(triton.cdiv(t,16),b*10)](qr,keys,vals,*loc,att,t,t,t,10,n,32 if path else 0,num_warps=2,enable_fp_fusion=False)
            result=q

        # The output projection must never alias its input. In relay child
        # layers the result lives in the old local projection region.
        self.cursor=0 if t>1 and self.mode=='relay' and path else b*t*320
        if getattr(self,'residual_fusion',False):
            _residual_mm[(triton.cdiv(b*t,16),5,1)](result,self.p[a+'out'],x,b*t,320,320,1,320,1,32,64,num_warps=2)
            return x
        out=self._buf(b,t,320)
        _mm[(triton.cdiv(b*t,16),5,1)](result,self.p[a+'out'],out,b*t,320,320,1,320,1,32,64,num_warps=2)
        return x.add_(out)

    def _forward(self,ids):
        b,t=ids.shape
        m=b*t
        buf=self.residual[:m]
        torch.index_select(self.p['emb'],0,ids.view(-1),out=buf)
        x=buf.view(b,t,320)
        rows=triton.cdiv(m,16)
        for i in range(8):
            x=self._layer(x,i)
            a=f'l{i}_'
            self.cursor=0
            gate=self._buf(b,t,1024)
            temp=self._buf(b,t,320)
            _norm[(m,)](x,self.p[a+'ff_norm'],temp,320)
            _mm[(rows,16,1)](temp,self.p[a+'gate'],gate,m,320,1024,1,1024,1,32,64,num_warps=2)
            torch.nn.functional.silu(gate,inplace=True)
            _mm_mul[(rows,16)](temp,self.p[a+'expand'],gate,m,num_warps=2)
            if getattr(self,'residual_fusion',False):
                _residual_mm[(rows,5,1)](gate,self.p[a+'down'],x,m,1024,320,1,320,1,32,64,num_warps=2)
                continue
            _mm[(rows,5,1)](gate,self.p[a+'down'],temp,m,1024,320,1,320,1,32,64,num_warps=2)
            x.add_(temp)
        self.pos.add_(t)
        self.cursor=0
        last=self._buf(b,320)
        normed=self._buf(b,320)
        last.copy_(x[:,-1])
        _norm[(b,)](last,self.p['final_norm'],normed,320)
        _mm[(triton.cdiv(b,16),triton.cdiv(self.c.vocab,64),1)](normed,self.p['emb'],self.logits,
            b,320,self.c.vocab,1,1,320,32,64,num_warps=2)
        return self.logits
