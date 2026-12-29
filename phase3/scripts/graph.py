from scripts.study import *

class Graph:
    def __init__(self,m,x,y):
        self.x=x.clone()
        self.y=y.clone()
        self.m=m
        m.train()
        self.ops=StaticOps()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):self.compute()
        torch.cuda.current_stream().wait_stream(side)
        self.g=torch.cuda.CUDAGraph()
        m.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.g):
            self.loss,self.norm=self.compute()

    def compute(self):
        self.m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=forward(self.m.config,self.m.weights,self.ops,self.x)
        loss=F.cross_entropy(z.flatten(0,1).float(),self.y.flatten())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.m.parameters(),1.,error_if_nonfinite=False)
        return loss.detach(),norm

    def replay(self,x,y):
        self.x.copy_(x)
        self.y.copy_(y)
        self.g.replay()
        return self.loss,self.norm

    def check(self,x,y):
        # Compare a different batch to uncaptured ordinary PyTorch, without optimizer updates.
        self.replay(x,y)
        m=self.m
        grad=[p.grad for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(x)
        loss=F.cross_entropy(z.flatten(0,1).float(),y.flatten())
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        with torch.no_grad():
            gap=max(torch.stack([(p.grad-g).abs().max() for p,g in zip(m.parameters(),grad)]).tolist())
            result=dict(loss_abs=abs(loss.item()-self.loss.item()),grad_max_abs=gap,
                        grad_norm_abs=abs(gn.item()-self.norm.item()))
        for p,g in zip(m.parameters(),grad):p.grad=g
        assert result['loss_abs']<1e-6 and gap<1e-6,result
        return result
