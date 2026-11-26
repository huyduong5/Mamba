"""Single-factor full TRAIN ablation; reuses each seed's baseline recipe."""
import argparse,fcntl,hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import yaml,torch,ultralytics
from ultralytics import YOLO
from lumen_mamba.train import LumenTrainer
from lumen_mamba.model import LumenModel
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[0,1,2],required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[1];tiny=r.parents[1]
base=tiny/'experiments/lumen_mamba/results'/f'baseline_1536_b2_30ep_s{a.seed}'
original=yaml.safe_load((base/'args.yaml').read_text());args=dict(original)
out=r/'results'/f'hue0_1536_b2_30ep_s{a.seed}';out.mkdir(parents=True,exist_ok=True)
lock=(out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (out/'manifest.json').exists(),'Existing run; inspect before retry'
assert ultralytics.__version__=='8.4.175'
assert original['hsv_h']==0.015 and original['seed']==a.seed and original['epochs']==30
weights=Path(args.pop('model'));args.pop('save_dir',None)
args.update(hsv_h=0.0,project=str(out.parent),name=out.name,device='0',exist_ok=True)
assert Path(args['data']).name=='data_tune.yaml' and args['resume'] is False
old_manifest=json.loads((base/'manifest.json').read_text())
assert hashlib.sha256(Path(args['data']).read_bytes()).hexdigest()==old_manifest['data_sha256']
LumenTrainer.lumen_options={'base':'yolo26n','backend':'baseline','nwd_lambda':0.0}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'seed':a.seed,'hypothesis':'Removing hue perturbation may preserve traffic-light color; not yet demonstrated','baseline':str(base),'change':{'hsv_h':[0.015,0.0]},'args':args,'weights':str(weights),'weights_sha256':sha(weights),'baseline_args_sha256':sha(base/'args.yaml'),'data_sha256':sha(args['data']),'script_sha256':sha(__file__),'torch':torch.__version__,'ultralytics':ultralytics.__version__}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def state(s,**kw):(out/'status.json').write_text(json.dumps({'status':s,'pid':os.getpid(),**kw}))
state('RUNNING')
try:
 YOLO(str(weights)).train(trainer=LumenTrainer,**args)
 assert isinstance(YOLO(str(out/'weights/best.pt')).model,LumenModel)
 state('SUCCESS')
except BaseException as e:state('FAILED',error=repr(e));raise
