import torch
from lumen_mamba.model import LumenModel, AdditiveNWD
from ultralytics.cfg import get_cfg

torch.set_num_threads(2)
a=LumenModel(lumen={'backend':'baseline'}).eval()
b=LumenModel(lumen={'backend':'cnn_control','hidden':32,'nwd_lambda':0.1}).eval()
b.load(a)
b.lumen_adapter.alpha.data.zero_();b.lumen_adapter.beta.data.zero_()
x=torch.rand(1,3,64,64)
with torch.no_grad():
 ya=a(x);yb=b(x)
 if isinstance(ya,tuple):ya,yb=ya[0],yb[0]
 torch.testing.assert_close(ya,yb)
b.args=get_cfg();criterion=b.init_criterion()
parts=[getattr(criterion,k,None) for k in ['one2many','one2one']]
assert sum(isinstance(getattr(p,'bbox_loss',None),AdditiveNWD) for p in parts)==2
print('Disabled adapter equivalence + both native loss branches PASS')
