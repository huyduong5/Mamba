"""Native Ultralytics evaluation, explicitly not the shared bucket scorer."""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from .model import LumenModel


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True);p.add_argument('--data',required=True)
    p.add_argument('--output',required=True);p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--allow-test',action='store_true');p.add_argument('--device',default='0')
    p.add_argument('--imgsz',type=int,default=1536);p.add_argument('--batch',type=int,default=2)
    a=p.parse_args()
    if a.split=='test' and not a.allow_test:p.error('Frozen confirmation only: specify --allow-test')
    out=Path(a.output).resolve()
    if (out/'metrics_native.json').exists():raise FileExistsError(out)
    model=YOLO(a.weights)
    if not isinstance(model.model,LumenModel):raise TypeError('Expected LUMEN checkpoint')
    m=model.val(data=a.data,split=a.split,device=a.device,imgsz=a.imgsz,batch=a.batch,
                workers=0,half=False,conf=0.001,iou=0.7,project=str(out.parent),name=out.name,
                exist_ok=True,save_json=True,plots=False)
    (out/'metrics_native.json').write_text(json.dumps({'scorer':'ultralytics_native',
        'split':a.split,'weights':str(Path(a.weights).resolve()),'metrics':m.results_dict,
        'speed':m.speed},indent=2))

if __name__=='__main__':main()
