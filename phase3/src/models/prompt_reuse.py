"""Decode reuses three immutable prompt prefixes in the otherwise idle prefill arena."""
import torch
import triton
import triton.language as tl
from .graph_runtime import _rotate,_add
from .deep_runtime import DeepRuntime,_finish_group


@triton.jit
def _fill_prefix(K,V,DK,DV,UK,UV,K1,V1,K2,V2,K3,V3,B,C,LIMIT:tl.constexpr,RV:tl.constexpr):
    # Called once after the prefill graph has finished using its workspace.
    g=tl.program_id(1)
    j=tl.program_id(0)*64+tl.arange(0,64)
    d=tl.arange(0,32)
    ok=j<LIMIT
    ix=(g*C+j[:,None])*32+d[None,:]
    dest=(g*LIMIT+j[:,None])*32+d[None,:]
    k=tl.load(K+ix)
    v=tl.load(V+ix)
    k1=_add(k,DK,UK,j,ok,g,0,B,5,C,8)
    v1=_add(v,DV,UV,j,ok,g,0,B,5,C,RV)
    tl.store(K1+dest,k1)
    tl.store(V1+dest,v1)
    tl.store(K2+dest,_add(k,DK,UK,j,ok,g,1,B,5,C,8))
    tl.store(V2+dest,_add(v,DV,UV,j,ok,g,1,B,5,C,RV))
    tl.store(K3+dest,_add(k1,DK,UK,j,ok,g,2,B,5,C,8))
    tl.store(V3+dest,_add(v1,DV,UV,j,ok,g,2,B,5,C,RV))


@triton.jit
def _prompt_block(Q,K,V,DK,DV,UK,UV,LK,LV,Cos,Sin,Pos,S,Y,PK,PV,WK,WV,
                  B,C,TILES,LIMIT:tl.constexpr,
                  A:tl.constexpr,E:tl.constexpr,F:tl.constexpr,
                  LAST:tl.constexpr,SAVE:tl.constexpr,RV:tl.constexpr):
    a=tl.program_id(0)
    g=tl.program_id(1)
    i=tl.arange(0,16)
    d=tl.arange(0,32)
    pos=tl.load(Pos)
    h=g*2+i
    j=a*64+tl.arange(0,64)
    ok=j<=pos
    q=tl.load(Q+h[:,None]*32+d[None,:],i[:,None]<2,0.)
    q=_rotate(q,Cos,Sin,pos+i*0,i<2,16)
    ix=(g*C+j[:,None])*32+d[None,:]
    slot=(g*LIMIT+j[:,None])*32+d[None,:]
    if a*64<LIMIT:
        if SAVE:
            k=tl.load(WK+slot)
            v=tl.load(WV+slot)
        else:
            k=tl.load(PK+slot)
            v=tl.load(PV+slot)
            k=_add(k,DK,UK,j,ok,g,LAST,B,5,C,8)
            v=_add(v,DV,UV,j,ok,g,LAST,B,5,C,RV)
    else:
        k=tl.load(K+ix,ok[:,None],0.)
        v=tl.load(V+ix,ok[:,None],0.)
        k=_add(k,DK,UK,j,ok,g,A,B,5,C,8)
        v=_add(v,DV,UV,j,ok,g,A,B,5,C,RV)
        if E>=0:
            k=_add(k,DK,UK,j,ok,g,E,B,5,C,8)
            v=_add(v,DV,UV,j,ok,g,E,B,5,C,RV)
        if F>=0:
            k=_add(k,DK,UK,j,ok,g,F,B,5,C,8)
            v=_add(v,DV,UV,j,ok,g,F,B,5,C,RV)
    il=(g*32+j[:,None]%32)*32+d[None,:]
    near=(pos-j)<32
    k=tl.where(near[:,None],tl.load(LK+il,(ok&near)[:,None],0.),k)
    v=tl.where(near[:,None],tl.load(LV+il,(ok&near)[:,None],0.),v)
    k=_rotate(k,Cos,Sin,j,ok,64)
    score=tl.where(ok[None,:],tl.dot(q,tl.trans(k))*.1767766952966369,-float('inf'))
    tl.store(S+h[:,None]*(TILES*64)+j[None,:],score,i[:,None]<2)
    tl.store(Y+(g*(TILES*64)+j[:,None])*32+d[None,:],v)


class PrefixRuntime(DeepRuntime):
    """No extra allocations. Create read-only prefix slots at the end of prefill."""
    def __init__(self,model,batch,prompt,steps):
        if hasattr(model.config,"vp") or model.config.parents!=(-1,0,0,1,1,2,2,3) or prompt<128:
            raise ValueError('requires balanced K8 and prompt >=128')
        super().__init__(model,batch,prompt,steps,'relay')

    def _capture(self):
        active=self.b*max(1344,640+180*triton.cdiv(self.cap,64)*64)
        self.limit=self.t//64*64
        size=3*2*self.b*5*self.limit*32
        if active+size>self.arena.numel():raise ValueError('insufficient prefill scratch')
        bank=self.arena[active:active+size].view(3,2,self.b,5,self.limit,32)
        self.slot_bytes=size*2
        self.banks={i:tuple(t.unbind()) for i,t in enumerate(bank,1)}
        super()._capture()

    def _forward(self,ids):
        out=super()._forward(ids)
        if ids.shape[1]>1:
            _fill_prefix[(self.limit//64,self.b*5)](self.global_kv[0][0],self.global_kv[1][0],
                *self.delta,*self.up,*self.banks[1],*self.banks[2],*self.banks[3],
                self.b,self.cap,self.limit,self.rv,num_warps=2,num_stages=1,enable_fp_fusion=False)
        return out

    def _decode(self,q,k,v,args,ring,edges,b,n):
        path=[e+1 for e in edges if e>=0]
        if not path:return super()._decode(q,k,v,args,ring,edges,b,n)
        parent=self.c.parents[path[-1]]
        save=path[-1] in self.banks
        source=self.banks.get(parent,(k,v))
        dest=self.banks.get(path[-1],(k,v))
        tiles=triton.cdiv(self.cap,64)
        result=self._buf(b,1,320)
        scores=self._buf(b,10,tiles,128).view(torch.float32)
        values=self._buf(b,n,tiles,64,32)
        _prompt_block[(tiles,b*n)](q,k,v,*args,*ring,self.cos,self.sin,self.pos,scores,values,
            *source,*dest,b,self.cap,tiles,self.limit,*edges,path[-1]-1,save,self.rv,
            num_warps=2,num_stages=1,enable_fp_fusion=False)
        _finish_group[(b*n,)](scores,values,self.pos,result,tiles,n,True,
            num_warps=2,enable_fp_fusion=False)
        return result
