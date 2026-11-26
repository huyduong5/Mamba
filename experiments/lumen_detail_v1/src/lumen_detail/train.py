"""python -m lumen_detail.train --config ... --data ... --output ..."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from .model import DetailModel


class DetailTrainer(DetectionTrainer):
    detail_options = {}

    def get_model(self, cfg=None, weights=None, verbose=True):
        names=self.data['names']
        labels=[names[i] for i in sorted(names)] if isinstance(names,dict) else list(names)
        if labels != ['off','green','red','yellow']:
            raise ValueError(f'Expected Bosch class contract, got {labels}')
        options=copy.deepcopy(self.detail_options)
        if isinstance(weights,DetailModel):
            options=weights.detail_config
        model=DetailModel(cfg=cfg,nc=self.data['nc'],verbose=verbose,detail=options)
        if weights is not None:
            source=weights.float().state_dict()
            target=model.state_dict()
            matched=[k for k,v in source.items() if k in target and target[k].shape==v.shape]
            model.pretrained_audit={'matched_keys':matched,
                'unmatched_source_keys':[k for k in source if k not in matched],
                'new_target_keys':[k for k in target if k not in matched]}
            model.load(weights)
        counts={'total':sum(p.numel() for p in model.parameters()),
                'adapter':sum(p.numel() for p in model.detail_adapter.parameters())}
        Path(self.save_dir).mkdir(parents=True,exist_ok=True)
        (Path(self.save_dir)/'model_audit.json').write_text(json.dumps({'params':counts,
             'config':options,'pretrained':getattr(model,'pretrained_audit',{})},indent=2))
        return model

    def build_optimizer(self, model, *args, **kwargs):
        optimizer=super().build_optimizer(model,*args,**kwargs)
        actual={id(p) for g in optimizer.param_groups for p in g['params']}
        missing=[n for n,p in model.named_parameters() if p.requires_grad and id(p) not in actual]
        if missing: raise RuntimeError(f'Optimizer omitted parameters: {missing}')
        return optimizer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--data',required=True)
    p.add_argument('--output',required=True);p.add_argument('--weights',default='yolo26n.pt')
    p.add_argument('--device',default='0');p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--imgsz',type=int,default=1536);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--fraction',type=float,default=1.);p.add_argument('--resume',action='store_true')
    p.add_argument('--no-amp',action='store_true')
    a=p.parse_args()
    if ultralytics.__version__!='8.4.175':raise RuntimeError('Requires ultralytics==8.4.175')
    cfg=json.loads(Path(a.config).read_text())
    if cfg.get('backend') not in ('local_only','detail_only'):
        raise ValueError('Expected local_only or detail_only')
    if cfg.get('base','yolo26n')!='yolo26n':raise ValueError('Only YOLO26n is supported')
    if cfg.get('nwd_lambda',0)!=0:raise ValueError('Native loss only for v1 initial screening')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=open(out/'.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=out/'status.json';manifest=out/'manifest.json'
    if manifest.exists() and not a.resume:raise RuntimeError('Existing run; inspect status and use a new output directory')
    data=Path(a.data).resolve()
    if not data.is_file():raise FileNotFoundError(data)
    if a.resume:
        raise NotImplementedError('Resume schedule must be verified before use; preserve checkpoint and inspect')
    else:
        weights=a.weights
        manifest.write_text(json.dumps({'config':cfg,'args':vars(a),'torch':torch.__version__,
            'ultralytics':ultralytics.__version__, 'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}, 'weights_sha256':hashlib.sha256(Path(weights).read_bytes()).hexdigest(), 'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest()},indent=2))
    DetailTrainer.detail_options=cfg
    state.write_text(json.dumps({'status':'RUNNING','pid':os.getpid()}))
    try:
        yolo=YOLO(str(weights))
        yolo.train(trainer=DetailTrainer,data=str(data),epochs=a.epochs,imgsz=a.imgsz,
                   batch=a.batch,device=a.device,seed=a.seed,workers=a.workers,
                   project=str(out.parent),name=out.name,exist_ok=True,
                   fraction=a.fraction,resume=str(weights) if a.resume else False,
                   amp=not a.no_amp,plots=False)
        loaded=YOLO(str(out/'weights/best.pt')).model
        if not isinstance(loaded,DetailModel):raise RuntimeError('Checkpoint lost DetailModel')
        if cfg.get('backend')!='baseline' and not any('detail_adapter' in k for k in loaded.state_dict()):
            raise RuntimeError('Checkpoint lost adapter')
        state.write_text(json.dumps({'status':'SUCCESS'}))
    except BaseException as e:
        state.write_text(json.dumps({'status':'FAILED','error':repr(e)}));raise

if __name__=='__main__':main()
