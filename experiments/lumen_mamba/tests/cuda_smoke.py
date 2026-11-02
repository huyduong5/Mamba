import copy
import io
import torch
from lumen_mamba.model import LumenModel

torch.manual_seed(0)
m=LumenModel(lumen={'backend':'mamba2','hidden':32}).cuda().train()
x=torch.randn(2,3,64,64,device='cuda')
with torch.autocast('cuda',dtype=torch.float16):
 outputs=m(x)
 # Native training outputs vary by head; use adapter directly to isolate gradients.
 loss=m.lumen_adapter(torch.randn(2,m.lumen_adapter.local.in_channels,8,8,device='cuda'),torch.randn(2,m.lumen_adapter.down.in_channels,4,4,device='cuda')).square().mean()
loss.backward()
assert m.lumen_adapter.context.mixer.in_proj.weight.grad is not None
assert torch.isfinite(loss)
m.eval(); y=m(x)
# Mimic checkpoint FP16 conversion performed by Ultralytics.
m.half();z=m(x.half())
buf=io.BytesIO();torch.save(m,buf);buf.seek(0)
loaded=torch.load(buf,weights_only=False).float().eval();loaded(x)
print('CUDA Mamba forward/backward, AMP, half checkpoint reload PASS')
