"""StarV decode using immutable remote keys and a single rank-two V edge."""
import torch
import triton
import triton.language as tl
from .deep_runtime import DeepRuntime, _finish_group
from .graph_runtime import _rotate, _add

@triton.jit
def _star_fill(K,DK,UK,Co,Si,Out,B,C,L:tl.constexpr):
    g=tl.program_id(1)
    j=tl.program_id(0)*64+tl.arange(0,64)
    d=tl.arange(0,32)
    ok=j<L
    k=tl.load(K+(g*C+j[:,None])*32+d[None,:])
    dst=Out+(g*L+j[:,None])*32+d[None,:]
    stride=B*5*L*32
    # One program walks one branch, sharing its unrotated parent.
    if tl.program_id(2)==0:
        k1=_add(k,DK,UK,j,ok,g,0,B,5,C,8)
        tl.store(dst,_rotate(k1,Co,Si,j,ok,64))
        k3=_add(k1,DK,UK,j,ok,g,2,B,5,C,8)
        tl.store(dst+2*stride,_rotate(k3,Co,Si,j,ok,64))
        k7=_add(k3,DK,UK,j,ok,g,6,B,5,C,8)
        tl.store(dst+6*stride,_rotate(k7,Co,Si,j,ok,64))
        k4=_add(k1,DK,UK,j,ok,g,3,B,5,C,8)
        tl.store(dst+3*stride,_rotate(k4,Co,Si,j,ok,64))
    else:
        k2=_add(k,DK,UK,j,ok,g,1,B,5,C,8)
        tl.store(dst+stride,_rotate(k2,Co,Si,j,ok,64))
        k5=_add(k2,DK,UK,j,ok,g,4,B,5,C,8)
        tl.store(dst+4*stride,_rotate(k5,Co,Si,j,ok,64))
        k6=_add(k2,DK,UK,j,ok,g,5,B,5,C,8)
        tl.store(dst+5*stride,_rotate(k6,Co,Si,j,ok,64))

@triton.jit
def _star_tile(Q,K,V,DK,DV,UK,UV,LK,LV,Co,Si,Pos,S,Y,Prefix,
               B,C,TILES,L:tl.constexpr,A:tl.constexpr,E:tl.constexpr,F:tl.constexpr,
               LAST:tl.constexpr,FULL:tl.constexpr=False):
    a=tl.program_id(0)
    g=tl.program_id(1)
    i=tl.arange(0,16)
    d=tl.arange(0,32)
    pos=tl.load(Pos)
    h=g*2+i
    j=a*64+tl.arange(0,64)
    ok=j<=pos
    q=tl.load(Q+h[:,None]*32+d[None,:],i[:,None]<2,0.)
    q=_rotate(q,Co,Si,pos+i*0,i<2,16)
    ix=(g*C+j[:,None])*32+d[None,:]
    if FULL:
        # At most 32 new positions. Every generated key is still local.
        il=(g*32+j[:,None]%32)*32+d[None,:]
        if a*64<L:
            k=tl.load(Prefix+(g*L+j[:,None])*32+d[None,:])
            v=tl.load(V+ix)
            v=_add(v,DV,UV,j,ok,g,LAST,B,5,C,2)
            if a*64==L-64:
                near=(pos-j)<32
                raw=tl.load(LK+il,near[:,None],0.)
                k=tl.where(near[:,None],_rotate(raw,Co,Si,j,ok,64),k)
                v=tl.where(near[:,None],tl.load(LV+il,near[:,None],0.),v)
        else:
            k=_rotate(tl.load(LK+il,ok[:,None],0.),Co,Si,j,ok,64)
            v=tl.load(LV+il,ok[:,None],0.)
    else:
        v=tl.load(V+ix,ok[:,None],0.)
        v=_add(v,DV,UV,j,ok,g,LAST,B,5,C,2)
        if a*64<L:
            k=tl.load(Prefix+(g*L+j[:,None])*32+d[None,:])
        else:
            k=tl.load(K+ix,ok[:,None],0.)
            k=_add(k,DK,UK,j,ok,g,A,B,5,C,8)
            if E>=0:k=_add(k,DK,UK,j,ok,g,E,B,5,C,8)
            if F>=0:k=_add(k,DK,UK,j,ok,g,F,B,5,C,8)
            il=(g*32+j[:,None]%32)*32+d[None,:]
            near=(pos-j)<32
            k=tl.where(near[:,None],tl.load(LK+il,(ok&near)[:,None],0.),k)
            v=tl.where(near[:,None],tl.load(LV+il,(ok&near)[:,None],0.),v)
            k=_rotate(k,Co,Si,j,ok,64)
    score=tl.where(ok[None,:],tl.dot(q,tl.trans(k))*.1767766952966369,-float('inf'))
    tl.store(S+h[:,None]*(TILES*64)+j[None,:],score,i[:,None]<2)
    tl.store(Y+(g*(TILES*64)+j[:,None])*32+d[None,:],v)

class StarRuntime(DeepRuntime):
    def __init__(self,model,batch,prompt,steps):
        c=model.config
        if getattr(c,'vp',())!=(-1,)+(0,)*7 or c.vr!=(0,)+(2,)*7:
            raise ValueError('StarV K8/V2 only')
        super().__init__(model,batch,prompt,steps,'relay')

    def _capture(self):
        # Leave the decode workspace and the last 31 local positions untouched.
        active=self.b*max(1344,640+180*triton.cdiv(self.cap,64)*64)
        width=self.b*7*5*32
        limit=min(self.t-31,(self.arena.numel()-active)//width)
        self.limit=max(0,limit//64)*64
        self.full=(getattr(self,'cover_tail',False) and self.cap-self.t<=32
                   and self.t%64==0 and self.t*width<=self.arena.numel()-active)
        if self.full:self.limit=self.t
        self.slot_bytes=2*self.limit*width
        if self.limit:
            self.prefix=self.arena[active:active+self.limit*width].view(7,self.b,5,self.limit,32)
        super()._capture()

    def _forward(self,ids):
        out=super()._forward(ids)
        if ids.shape[1]>1 and self.limit:
            _star_fill[(self.limit//64,self.b*5,2)](self.global_kv[0][0],self.delta[0],self.up[0],
                self.cos,self.sin,self.prefix,self.b,self.cap,self.limit,
                num_warps=2,num_stages=1,enable_fp_fusion=False)
        return out

    def _decode(self,q,k,v,args,ring,edges,b,n):
        last=max(edges)
        if last<0 or not self.limit:return super()._decode(q,k,v,args,ring,edges,b,n)
        tiles=triton.cdiv(self.cap,64)
        out=self._buf(b,1,320)
        scores=self._buf(b,10,tiles,128).view(torch.float32)
        values=self._buf(b,n,tiles,64,32)
        _star_tile[(tiles,b*n)](q,k,v,*args,*ring,self.cos,self.sin,self.pos,scores,values,
            self.prefix[last],b,self.cap,tiles,self.limit,*edges,last,self.full,
            num_warps=getattr(self,'tile_warps',2),num_stages=1,enable_fp_fusion=False)
        _finish_group[(b*n,)](scores,values,self.pos,out,tiles,n,True,num_warps=2,enable_fp_fusion=False)
        return out
