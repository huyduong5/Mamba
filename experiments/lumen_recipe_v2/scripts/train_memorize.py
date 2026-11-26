import os,json,hashlib,fcntl
from pathlib import Path
from datetime import datetime,timezone
from ultralytics import YOLO
from lumen_mamba.train import LumenTrainer
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/memorize_train32_s0';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (OUT/'manifest.json').exists(),'Existing run; inspect before retry'
LumenTrainer.lumen_options={'base':'yolo26n','backend':'baseline','nwd_lambda':0.0}
weights=Path('/mnt/data8tb/huydq/projects/tinylight-mamba/yolo26n.pt')
args=dict(data=str(ROOT/'artifacts/memorize_train32.yaml'),epochs=100,imgsz=1536,batch=2,workers=0,device=0,seed=0,project=str(OUT.parent),name=OUT.name,exist_ok=True,amp=True,plots=False,patience=100,mosaic=0.0,mixup=0.0,copy_paste=0.0,hsv_h=0.0,hsv_s=0.0,hsv_v=0.0,degrees=0.0,translate=0.0,scale=0.0,shear=0.0,perspective=0.0,flipud=0.0,fliplr=0.0)
manifest={'purpose':'TRAIN-ONLY memorization diagnostic; val aliases the same 32 TRAIN images. NOT generalization or benchmark.', 'timestamp_utc':datetime.now(timezone.utc).isoformat(),'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'args':args}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
def status(s,**kw):(OUT/'status.json').write_text(json.dumps({'status':s,'pid':os.getpid(),**kw}))
status('RUNNING')
try:
 YOLO(str(weights)).train(trainer=LumenTrainer,**args)
 status('SUCCESS')
except BaseException as e:
 status('FAILED',error=repr(e));raise
