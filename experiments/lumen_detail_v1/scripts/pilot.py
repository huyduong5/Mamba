"""Three full-resolution training steps + EMA + validation inference memory check."""
import argparse,copy,json
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from lumen_detail.model import DetailModel
p=argparse.ArgumentParser();p.add_argument('--backend',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True)
a=p.parse_args();torch.manual_seed(0)
m=DetailModel(detail={'backend':a.backend,'hidden':48 if a.backend=='local_only' else 32,'nwd_lambda':0}).cuda().train()
m.load(YOLO(a.weights).model);m.args=get_cfg();m.class_weights=None
optimizer=torch.optim.AdamW(m.parameters(),lr=0.001)
ema=copy.deepcopy(m).eval();ema.requires_grad_(False)
torch.cuda.reset_peak_memory_stats()
for step in range(3):
 batch={'img':torch.rand(2,3,1536,1536,device='cuda'),
        'batch_idx':torch.tensor([0,1],device='cuda'),
        'cls':torch.tensor([[1.],[2.]],device='cuda'),
        'bboxes':torch.tensor([[.5,.5,.01,.015],[.3,.4,.01,.02]],device='cuda')}
 optimizer.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.float16):loss,items=m(batch)
 loss.sum().backward()
 assert torch.isfinite(loss).all()
 for name,p in m.detail_adapter.named_parameters():
  assert p.grad is not None and p.grad.isfinite().all(),name
 optimizer.step();print('STEP',step,'loss',loss.detach().tolist(),flush=True)
train_peak=torch.cuda.max_memory_allocated()
optimizer.zero_grad(set_to_none=True)
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):ema(torch.rand(4,3,1536,1536,device='cuda'))
torch.cuda.synchronize()
result={'backend':a.backend,'train_peak_mib':train_peak/2**20,'total_peak_mib':torch.cuda.max_memory_allocated()/2**20,'status':'PASS'}
Path(a.out).write_text(json.dumps(result,indent=2));print(result,flush=True)
