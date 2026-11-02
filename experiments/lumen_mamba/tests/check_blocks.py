import torch
from lumen_mamba.blocks import ContextAdapter, tiny_nwd

torch.manual_seed(0)
m = ContextAdapter(16, 32, hidden=32, backend='cnn_control')
x = torch.randn(2,16,15,19,requires_grad=True)
y = m(x,torch.randn(2,32,8,10))
assert y.shape == x.shape
y.square().mean().backward()
assert m.gate.weight.grad.abs().sum() > 0
m.alpha.data.zero_();m.beta.data.zero_()
assert torch.equal(m(x,torch.randn(2,32,8,10)),x)
p=torch.tensor([[10.,10.,4.,6.]],requires_grad=True)
t=p.detach().clone()
l=tiny_nwd(p,t,torch.ones(1));assert l.abs()<1e-6
l.backward();assert torch.isfinite(p.grad).all()
assert tiny_nwd(p.detach()+2,t,torch.ones(1)) > l
empty=torch.empty(0,4,requires_grad=True)
tiny_nwd(empty,empty.detach(),torch.empty(0)).backward()
assert empty.grad is not None
print('CPU controls/loss passed; Mamba CUDA integration NOT tested')
