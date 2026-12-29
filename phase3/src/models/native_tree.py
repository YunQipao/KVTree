"""Torch backend for the shared native KVTree architecture.
Requires PyTorch.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .native_tree_core import TreeConfig, TreeCache, init_arrays, forward

class TorchOps:
    @staticmethod
    def embed(a,ids):return F.embedding(ids,a)
    @staticmethod
    def const(x,like):return torch.as_tensor(x,device=like.device,dtype=like.dtype)
    @staticmethod
    def clone(x):return x.detach().clone()
    @staticmethod
    def nbytes(x):return x.untyped_storage().nbytes()
    @staticmethod
    def transpose(x,axes):return x.permute(*axes)
    @staticmethod
    def mean(x,axis,keep):return x.mean(dim=axis,keepdim=keep)
    @staticmethod
    def cat(xs,axis):return torch.cat(xs,dim=axis)
    @staticmethod
    def repeat(x,n,axis):return x.repeat_interleave(n,dim=axis)
    @staticmethod
    def silu(x):return F.silu(x)
    @staticmethod
    def attention(q,k,v,allow,d):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=torch.as_tensor(allow,device=q.device,dtype=torch.bool))
ops=TorchOps()
class NativeTreeLM(nn.Module):
    def __init__(self,c:TreeConfig,seed=0):
        super().__init__();self.config=c.validate()
        self.weights=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v)) for k,v in init_arrays(c,seed).items()})
    def forward(self,ids,cache=None):
        if cache is not None and torch.is_grad_enabled():
            raise ValueError('cache inference only: use torch.inference_mode()')
        return forward(self.config,self.weights,ops,ids,cache)
