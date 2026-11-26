import copy,sys,tempfile
from pathlib import Path
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from lumen_detail.model import DetailModel

torch.set_num_threads(2)
base=DetectionModel('yolo26n.yaml',nc=4,verbose=False).eval()
counts={}
for backend,h in [('local_only',48),('detail_only',32)]:
 m=DetailModel(detail={'backend':backend,'hidden':h}).eval();m.load(base)
 counts[backend]=sum(p.numel() for p in m.detail_adapter.parameters())
 m.detail_adapter.beta.data.zero_()
 x=torch.rand(2,3,64,96)
 with torch.no_grad():
  original=base(x); actual=m(x)
  torch.testing.assert_close(actual[0],original[0])
 m.detail_adapter.beta.data.fill_(.01);m.train();m.args=get_cfg();m.class_weights=None
 batch={'img':x,'batch_idx':torch.tensor([0,1]),'cls':torch.tensor([[1.],[2.]]),
        'bboxes':torch.tensor([[.5,.5,.1,.1],[.3,.4,.1,.2]])}
 loss,items=m(batch);loss.sum().backward()
 assert torch.isfinite(loss).all()
 for n,p in m.detail_adapter.named_parameters():
  assert p.grad is not None and p.grad.isfinite().all(),n
 assert m.detail_adapter.path[0].weight.grad.abs().sum()>0
 with tempfile.TemporaryDirectory() as d:
  path=Path(d)/'model.pt';torch.save(m,path);r=torch.load(path,weights_only=False).eval()
  m.eval()
  with torch.no_grad():torch.testing.assert_close(r(x)[0],m(x)[0])
 print('PASS',backend,'params',counts[backend], 'zero equivalence / gradient / reload')
assert abs(counts['local_only']/counts['detail_only']-1)<.05
print('PASS matched adapter parameters',counts)
