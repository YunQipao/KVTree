"""Inference only. Fixed prompt size and dynamic decode position on device.
The original FP32 training and evaluation path stays independent.
"""
import torch
import triton
import triton.language as tl
from .runtime_bf16 import BF16Runtime, mm, norm, attention

@triton.jit
def _write(X,Y,Pos,T:tl.constexpr,C:tl.constexpr,N:tl.constexpr,R:tl.constexpr,
           RING:tl.constexpr):
    # Write the new tokens only. A long prompt only keeps the ring's final C items.
    j=tl.program_id(0)*128+tl.arange(0,128)
    bh=tl.program_id(1)
    t=j//R+tl.maximum(0,T-C)
    r=j%R
    y=tl.load(Pos)+t
    if RING:y=y%C
    x=tl.load(X+((bh//N*T+t)*N+bh%N)*R+r,t<T,0.)
    tl.store(Y+(bh*C+y)*R+r,x,t<T)

def write(x,y,pos,ring=False):
    b,n,c,r=y.shape
    t=x.shape[1]
    _write[(triton.cdiv(min(c,t)*r,128),b*n)](x,y,pos,t,c,n,r,ring,num_warps=2)

@triton.jit
def _rotate(k,Cos,Sin,j,valid,M:tl.constexpr):
    d=tl.arange(0,16)
    a,b=tl.split(tl.permute(tl.reshape(k,(M,2,16)),(0,2,1)))
    ix=j[:,None]*16+d[None,:]
    co=tl.load(Cos+ix,valid[:,None],0.)
    si=tl.load(Sin+ix,valid[:,None],0.)
    lo=((a*co).to(tl.bfloat16)-(b*si).to(tl.bfloat16)).to(tl.bfloat16)
    hi=((a*si).to(tl.bfloat16)+(b*co).to(tl.bfloat16)).to(tl.bfloat16)
    return tl.reshape(tl.permute(tl.join(lo,hi),(0,2,1)),(M,32))

@triton.jit
def _add(base,D,U,j,valid,g,layer,B,N:tl.constexpr,C,R:tl.constexpr):
    r=tl.arange(0,16)
    d=tl.arange(0,32)
    x=tl.load(D+((layer*B*N+g)*C+j[:,None])*R+r[None,:],
              valid[:,None]&(r[None,:]<R),0.)
    u=tl.load(U+((layer*N+g%N)*R+r[:,None])*32+d[None,:],r[:,None]<R,0.)
    # Match the projection round and the residual round at every edge.
    return (base+tl.dot(x,u).to(tl.bfloat16)).to(tl.bfloat16)

@triton.jit
def _fused(Q,K,V,DK,DV,UK,UV,LK,LV,Cos,Sin,Pos,O,
           B,T,N:tl.constexpr,C,DECODE:tl.constexpr,
           A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,RK:tl.constexpr,RV:tl.constexpr):
    h=tl.program_id(1)
    g=h//(10//N)
    i=tl.program_id(0)*16+tl.arange(0,16)
    d=tl.arange(0,32)
    start=tl.load(Pos)
    s=start+T
    pos=start+i
    off=((h//10*T+i[:,None])*10+h%10)*32+d[None,:]
    q=tl.load(Q+off,i[:,None]<T,0.)
    q=_rotate(q,Cos,Sin,pos,i<T,16)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,32),0.,tl.float32)
    end=tl.minimum(s,start+tl.program_id(0)*16+16)
    for a in range(0,tl.cdiv(end,64)):
        j=a*64+tl.arange(0,64)
        valid=j<s
        ix=(g*C+j[:,None])*32+d[None,:]
        k=tl.load(K+ix,valid[:,None],0.)
        v=tl.load(V+ix,valid[:,None],0.)
        dist=pos[:,None]-j[None,:]
        if A1>=0:
            k=_add(k,DK,UK,j,valid,g,A1,B,N,C,RK)
            v=_add(v,DV,UV,j,valid,g,A1,B,N,C,RV)
            if A2>=0:
                k=_add(k,DK,UK,j,valid,g,A2,B,N,C,RK)
                v=_add(v,DV,UV,j,valid,g,A2,B,N,C,RV)
            if A3>=0:
                k=_add(k,DK,UK,j,valid,g,A3,B,N,C,RK)
                v=_add(v,DV,UV,j,valid,g,A3,B,N,C,RV)
            if DECODE:
                il=(g*32+j[:,None]%32)*32+d[None,:]
            else:
                il=((g//N*T+j[:,None])*N+g%N)*32+d[None,:]
            lk=tl.load(LK+il,valid[:,None],0.)
            lv=tl.load(LV+il,valid[:,None],0.)
            lk=_rotate(lk,Cos,Sin,j,valid,64)
        k=_rotate(k,Cos,Sin,j,valid,64)
        score=tl.dot(q,tl.trans(k))
        if A1>=0:
            score=tl.where(dist<32,tl.dot(q,tl.trans(lk)),score)
        score=tl.where((dist>=0)&valid[None,:],score*.1767766952966369,-float('inf'))
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))  # reference denominator has one FP32 rounding
        if A1>=0:
            acc=tl.dot(tl.where(dist<32,p,0.).to(tl.bfloat16),lv,acc)
            p=tl.where(dist<32,0.,p)
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    tl.store(O+off,acc/den[:,None],i[:,None]<T)

@triton.jit
def _read_tiles(K,V,DK,DV,UK,UV,LK,LV,Cos,Sin,Pos,Keys,Values,
           B,N:tl.constexpr,C,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
           RK:tl.constexpr,RV:tl.constexpr):
    g=tl.program_id(1)
    d=tl.arange(0,32)
    start=tl.load(Pos)
    s=start+1
    a=tl.program_id(0)
    j=a*64+tl.arange(0,64)
    valid=j<s
    ix=(g*C+j[:,None])*32+d[None,:]
    k=tl.load(K+ix,valid[:,None],0.)
    v=tl.load(V+ix,valid[:,None],0.)
    if A1>=0:
        k=_add(k,DK,UK,j,valid,g,A1,B,N,C,RK)
        v=_add(v,DV,UV,j,valid,g,A1,B,N,C,RV)
        if A2>=0:
            k=_add(k,DK,UK,j,valid,g,A2,B,N,C,RK)
            v=_add(v,DV,UV,j,valid,g,A2,B,N,C,RV)
        if A3>=0:
            k=_add(k,DK,UK,j,valid,g,A3,B,N,C,RK)
            v=_add(v,DV,UV,j,valid,g,A3,B,N,C,RV)
        il=(g*32+j[:,None]%32)*32+d[None,:]
        lk=tl.load(LK+il,valid[:,None],0.)
        lv=tl.load(LV+il,valid[:,None],0.)
        k=tl.where((start-j[:,None])<32,lk,k)
        v=tl.where((start-j[:,None])<32,lv,v)
    k=_rotate(k,Cos,Sin,j,valid,64)
    tl.store(Keys+ix,k,valid[:,None])
    tl.store(Values+ix,v,valid[:,None])

@triton.jit
def _read_reduce(Q,Keys,Values,Cos,Sin,Pos,O,N:tl.constexpr,C,LOCAL:tl.constexpr):
    # Keep exactly the original left-to-right softmax updates and BF16 dot order.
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
    for a in range(0,tl.cdiv(pos+1,64)):
        j=a*64+tl.arange(0,64)
        ix=(g*C+j[:,None])*32+d[None,:]
        v=tl.load(Values+ix,j[:,None]<=pos,0.)
        k=tl.load(Keys+ix,j[:,None]<=pos,0.)
        score=tl.where(j[None,:]<=pos,tl.dot(q,tl.trans(k))*.1767766952966369,-float('inf'))
        top=tl.maximum(mx,tl.max(score,1))
        p=tl.exp(score-top[:,None])
        adj=tl.exp(mx-top)
        acc=acc*adj[:,None]
        den=tl.fma(den,adj,tl.sum(p,1))  # reference denominator has one FP32 rounding
        if LOCAL:
            near=(pos-j[None,:])<32
            acc=tl.dot(tl.where(near,p,0.).to(tl.bfloat16),v,acc)
            p=tl.where(near,0.,p)
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        mx=top
    tl.store(O+h*32+i[:,None]*32+d[None,:],acc/den[:,None],i[:,None]==0)

@triton.jit
def _head(X,Cos,Sin,Y,T,N:tl.constexpr,ROT:tl.constexpr):
    g=tl.program_id(1)
    j=tl.program_id(0)*32+tl.arange(0,32)
    d=tl.arange(0,32)
    valid=j<T
    il=((g//N*T+j[:,None])*N+g%N)*32+d[None,:]
    z=tl.load(X+il,valid[:,None],0.)
    if ROT:z=_rotate(z,Cos,Sin,j,valid,32)
    tl.store(Y+(g*T+j[:,None])*32+d[None,:],z,valid[:,None])

@triton.jit
def _vpath(v,DV,UV,j,valid,g,B,N:tl.constexpr,C,
           O1:tl.constexpr,R1:tl.constexpr,O2:tl.constexpr,R2:tl.constexpr,O3:tl.constexpr,R3:tl.constexpr):
    # Offsets count rank channels before the edge. The banks carry no padding.
    v=_add(v,DV+O1*B*N*C,UV+O1*N*32,j,valid,g,0,B,N,C,R1)
    if R2>0:
        v=_add(v,DV+O2*B*N*C,UV+O2*N*32,j,valid,g,0,B,N,C,R2)
    if R3>0:
        v=_add(v,DV+O3*B*N*C,UV+O3*N*32,j,valid,g,0,B,N,C,R3)
    return v

@triton.jit
def _stage(K,V,DK,DV,UK,UV,Cos,Sin,OutK,OutV,B,T,N:tl.constexpr,C,
           A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,RK:tl.constexpr,RV:tl.constexpr,
           O1:tl.constexpr=0,R1:tl.constexpr=0,O2:tl.constexpr=0,R2:tl.constexpr=0,
                  O3:tl.constexpr=0,R3:tl.constexpr=0,DEPTH:tl.constexpr=3):
    # Reconstruct a single transient prefill layer, then share it among query tiles.
    g=tl.program_id(1)
    j=tl.program_id(0)*64+tl.arange(0,64)
    d=tl.arange(0,32)
    valid=j<T
    ix=(g*C+j[:,None])*32+d[None,:]
    k=tl.load(K+ix,valid[:,None],0.)
    v=tl.load(V+ix,valid[:,None],0.)
    if R1>0:
        v=_vpath(v,DV,UV,j,valid,g,B,N,C,O1,R1,O2,R2,O3,R3)
    if A1>=0:
        k=_add(k,DK,UK,j,valid,g,A1,B,N,C,RK)
        if R1==0:
            v=_add(v,DV,UV,j,valid,g,A1,B,N,C,RV)
    if A2>=0:
        k=_add(k,DK,UK,j,valid,g,A2,B,N,C,RK)
        if R1==0:
            v=_add(v,DV,UV,j,valid,g,A2,B,N,C,RV)
    if A3>=0:
        k=_add(k,DK,UK,j,valid,g,A3,B,N,C,RK)
        if R1==0:
            v=_add(v,DV,UV,j,valid,g,A3,B,N,C,RV)
    for edge in tl.static_range(3,DEPTH):
        k=_add(k,DK,UK,j,valid,g,edge,B,N,C,RK)
        v=_add(v,DV,UV,j,valid,g,edge,B,N,C,RV)
    k=_rotate(k,Cos,Sin,j,valid,64)
    out=(g*T+j[:,None])*32+d[None,:]
    tl.store(OutK+out,k,valid[:,None])
    tl.store(OutV+out,v,valid[:,None])

class GraphRuntime:
    """One reusable fixed-shape slot. Prefill resets history, decode consumes one token.
    The output of graph replay is borrowed until the next replay.
    """
    def __init__(self,model,batch,prompt,steps,variant='graph',*,split=False):
        if variant not in ('prealloc','fused','graph','parallel','hybrid'):raise ValueError(variant)
        c=model.config
        if split and (variant!='prealloc' or c.method!='custom' or c.delta!=8 or
                      c.kr!=(0,)+(8,)*7 or c.parents!=(-1,0,0,1,1,2,2,3) or
                      (c.vp,c.vr) not in (((-1,0,0,0,0,2,2,3),(0,2,2,1,3,3,2,1)),
                                (c.parents,(0,2,2,1,3,3,2,1)),((-1,)+(0,)*7,(0,)+(2,)*7)) or
                      c.kv_heads!=5 or c.window!=32):
            raise ValueError('requires supported V relay configuration')
        chain=c.method=='residual' and getattr(self,'chain_enabled',False) and variant=='prealloc'
        self.cla=c.method=='cla' and getattr(self,'allow_cla',False) and variant=='prealloc'
        if (not split and not chain and not self.cla and c.method not in ('tree','gqa')) or c.layers!=8 or c.heads!=10 or c.width!=320:
            raise ValueError('expected a matched tree or GQA checkpoint')
        if min(batch,prompt,steps)<1 or prompt+steps>8192:raise ValueError('shape')
        self.b,self.t,self.cap=batch,prompt,prompt+steps
        self.variant=variant
        self.device=model.weights['emb'].device
        helper=BF16Runtime(model,self.cap)
        self.cos,self.sin=helper.cos,helper.sin
        self.p,self.c=model.weights,c
        self.tree=split or chain or c.method=='tree'
        if self.tree and not split and (c.window!=32 or c.delta not in (8,12) or getattr(c,'value_rank',0) not in (2,4)):
            raise ValueError('expected tree K8 or K12, V2 or V4, W32')
        self.rv=2 if split else c.value_rank if self.tree else 4
        self.paths=[]
        for i,parent in enumerate(c.parents):
            self.paths.append(() if parent<0 else self.paths[parent]+(i-1,))
        self.parents={p[:-1]:p for p in self.paths if p}
        self._history={}
        self.pos=torch.zeros(1,device=self.device,dtype=torch.int32)
        self.length=0
        def bank(num,n,r):
            return self.p['emb'].new_empty((num,batch,c.kv_heads,n,r))
        self.global_kv=[bank(1 if self.tree else 4 if self.cla else 8,self.cap,32) for _ in range(2)]
        self.delta=[bank(7,self.cap,r) for r in (c.delta,self.rv)] if self.tree else []
        self.local=[bank(4 if self.cla else 7,32,32) for _ in range(2)] if self.tree or self.cla else []
        self.kv_bytes=sum(t.numel()*t.element_size() for t in self.global_kv+self.delta+self.local)
        if split:
            # The V bank has seven times two rank channels across the whole tree.
            self.up=[torch.stack([self.p[f'l{i}_uk'] for i in range(1,8)]),
                     torch.cat([self.p[f'l{i}_uv'].flatten() for i in range(1,8)])]
            self.vbanks=[]
            self.vpaths=[(0,)*6]
            stride=batch*c.kv_heads*self.cap
            for i in range(1,8):
                r=c.vr[i]
                start=sum(c.vr[:i])
                self.vbanks.append(self.delta[1].view(-1).narrow(0,start*stride,r*stride))
                j=i
                offsets=()
                while j:
                    offsets=(sum(c.vr[:j]),c.vr[j])+offsets
                    j=c.vp[j]
                assert len(offsets)<=6
                self.vpaths.append(offsets+(0,)*(6-len(offsets)))
        else:
            self.up=[torch.stack([self.p[f'l{i}_u{s}'] for i in range(1,8)]) for s in 'kv'] if self.tree else []
        if variant in ('graph','parallel','hybrid'):self._capture()

    def _fuse(self,q,k,v,local,path):
        b,t,_=q.shape
        args=(*self.delta,*self.up,*local) if path else (k,)*6
        if self.variant=='hybrid' and t>1:
            n=self.c.kv_heads
            def heads(x,h,rotate):
                y=x.new_empty((b,h,t,32))
                _head[(triton.cdiv(t,32),b*h)](x,self.cos,self.sin,y,t,h,rotate,
                                               num_warps=2,enable_fp_fusion=False)
                return y
            key=q.new_empty((b,n,t,32))
            val=torch.empty_like(key)
            _stage[(triton.cdiv(t,64),b*n)](k,v,*args[:4],self.cos,self.sin,key,val,b,t,n,
                self.cap,*(path+(-1,)*(3-len(path))),self.c.delta,self.rv,num_warps=2,enable_fp_fusion=False)
            loc=(heads(local[0],n,True),heads(local[1],n,False)) if path else None
            return attention(heads(q,10,True),key,val,loc).transpose(1,2).reshape(b,t,320)
        out=torch.empty_like(q)
        if self.variant in ('parallel','hybrid') and t==1:
            n=self.c.kv_heads
            keys=torch.empty_like(k)
            values=torch.empty_like(v)
            _read_tiles[(triton.cdiv(self.cap,64),b*n)](k,v,*args,self.cos,self.sin,self.pos,
                keys,values,b,n,self.cap,*(path+(-1,)*(3-len(path))),self.c.delta,self.rv,
                num_warps=2,num_stages=1,enable_fp_fusion=False)
            _read_reduce[(b*10,)](q,keys,values,self.cos,self.sin,self.pos,out,n,self.cap,bool(path),
                                   num_warps=2,num_stages=2,enable_fp_fusion=False)
            return out
        _fused[(triton.cdiv(t,16),b*10)](q,k,v,*args,self.cos,self.sin,self.pos,out,
            b,t,self.c.kv_heads,self.cap,t==1,*(path+(-1,)*(3-len(path))),self.c.delta,self.rv,num_warps=2,num_stages=1,enable_fp_fusion=False)
        return out

    def _plain(self,q,k,v,local,path):
        b,t,_=q.shape
        n=self.c.kv_heads
        end=t+self.length
        def rot(x):
            co,si=self.cos[end-x.size(2):end],self.sin[end-x.size(2):end]
            a,b=x.chunk(2,-1)
            return torch.cat((a*co-b*si,a*si+b*co),-1)
        q=rot(q.view(b,t,10,32).transpose(1,2))
        k,v=k[:,:,:end],v[:,:,:end]
        if path:
            e=path[-1]
            k,v=self._history[path[:-1]]
            k=k+mm(self.delta[0][e,:,:,:end],self.up[0][e])
            v=v+mm(self.delta[1][e,:,:,:end],self.up[1][e])
        if self.tree and path in self.parents:self._history[path]=(k,v)
        if path and self.parents[path[:-1]]==path:del self._history[path[:-1]]
        if path:
            if t==1:
                ii=torch.arange(max(0,end-32),end,device=q.device)%32
                lk,lv=(a.index_select(2,ii) for a in local)
            else:lk,lv=(a.view(b,t,n,32).transpose(1,2) for a in local)
            local=(rot(lk),lv)
        return attention(q,rot(k),v,local).transpose(1,2).reshape(b,t,320)

    def _layer(self,x,i):
        p=self.p
        a=f'l{i}_'
        z=norm(x,p[a+'norm'])
        q=mm(z,p[a+'q'])
        k,v=(t[0 if self.tree else i] for t in self.global_kv)
        local=None
        path=self.paths[i]
        if path:
            for j,s in enumerate('kv'):
                write(mm(z,p[a+'d'+s]),self.delta[j][i-1],self.pos)
            own=(mm(z,p[a+'key']),mm(z,p[a+'value']))
            ring=tuple(t[i-1] for t in self.local)
            for u,h in zip(own,ring):write(u,h,self.pos,True)
            local=ring if x.shape[1]==1 else own
        else:
            write(mm(z,p[a+'key']),k,self.pos)
            write(mm(z,p[a+'value']),v,self.pos)
        del z
        if self.variant=='prealloc':att=self._plain(q,k,v,local,path)
        else:att=self._fuse(q,k,v,local,path)
        return x+mm(att,p[a+'out'])

    def _forward(self,ids):
        x=self.p['emb'][ids]
        for i in range(8):
            x=self._layer(x,i)
            a=f'l{i}_'
            f=norm(x,self.p[a+'ff_norm'])
            gate=torch.nn.functional.silu(mm(f,self.p[a+'gate']),inplace=True)
            gate.mul_(mm(f,self.p[a+'expand']))
            del f
            x=x+mm(gate,self.p[a+'down'])
            del gate
        self.pos.add_(ids.shape[1])
        return mm(norm(x[:,-1:],self.p['final_norm']),self.p['emb'].T)

    @torch.inference_mode()
    def _capture(self):
        self.graphs=[]
        self.inputs=[torch.zeros(self.b,t,dtype=torch.long,device=self.device) for t in (self.t,1)]
        self.out=[]
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.pos.zero_()
                for x in self.inputs:self._forward(x)
            self.pos.zero_()
            for x in self.inputs:
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):y=self._forward(x)
                self.graphs.append(g)
                self.out.append(y)
        torch.cuda.current_stream().wait_stream(stream)

    def _run(self,ids,index):
        if (ids.shape!=(self.b,1 if index else self.t) or ids.dtype!=torch.long or
            ids.device!=self.device or torch.cuda.current_device()!=self.device.index or torch.is_autocast_enabled()):
            raise ValueError('wrong input shape, dtype or device')
        if self.variant in ('graph','parallel','hybrid'):
            self.inputs[index].copy_(ids)
            self.graphs[index].replay()
            return self.out[index]
        return self._forward(ids)

    @torch.inference_mode()
    def prefill(self,ids):
        self.pos.zero_()
        self.length=0
        out=self._run(ids,0)
        self.length=self.t
        return out

    @torch.inference_mode()
    def decode(self,ids):
        if not self.length or self.length>=self.cap:raise ValueError('prefill required or capacity exhausted')
        y=self._run(ids,1)
        self.length+=1
        return y
