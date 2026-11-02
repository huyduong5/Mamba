"""Batch-one model latency (not end-to-end latency)."""
import argparse,json,time,statistics
from pathlib import Path
import torch
from ultralytics import YOLO
from .model import LumenModel

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True)
 p.add_argument('--imgsz',type=int,default=1536);p.add_argument('--device',default='cuda:0')
 p.add_argument('--output',required=True);a=p.parse_args()
 m=YOLO(a.weights).model.to(a.device).float().eval()
 if not isinstance(m,LumenModel):raise TypeError('Expected LumenModel')
 x=torch.zeros(1,3,a.imgsz,a.imgsz,device=a.device);times=[]
 def sync():
  if x.is_cuda:torch.cuda.synchronize(x.device)
 with torch.inference_mode():
  for _ in range(50):m(x)
  sync()
  if x.is_cuda:torch.cuda.reset_peak_memory_stats(x.device)
  for _ in range(200):
   sync();start=time.perf_counter();m(x);sync();times.append(1000*(time.perf_counter()-start))
 Path(a.output).write_text(json.dumps({'scope':'model_only_fp32_batch1','median_ms':statistics.median(times),
  'p95_ms':sorted(times)[189],'params':sum(p.numel() for p in m.parameters()),
  'peak_allocated':torch.cuda.max_memory_allocated(x.device) if x.is_cuda else None},indent=2))
if __name__=='__main__':main()
