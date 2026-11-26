"""Fixed validation resolution diagnostic. Custom tiled inference inspired by SAHI, not its official implementation."""
import argparse,datetime,fcntl,hashlib,importlib.util,json,os,time
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
import ultralytics
from lumen_mamba.model import LumenModel
from tinylight_mamba.eval_extra.ap_by_bucket import split_images


def origins(length, tile=640, stride=512):
    if length <= tile: return [0]
    starts=list(range(0,length-tile+1,stride))
    if starts[-1]!=length-tile: starts.append(length-tile)
    return starts


def shift_clip(boxes,x,y,width,height):
    boxes=boxes.clone();boxes[:,:4]+=boxes.new_tensor([x,y,x,y])
    boxes[:,[0,2]]=boxes[:,[0,2]].clamp(0,width)
    boxes[:,[1,3]]=boxes[:,[1,3]].clamp(0,height)
    return boxes[(boxes[:,2]>boxes[:,0]) & (boxes[:,3]>boxes[:,1])]


def merge(boxes):
    if not boxes:return torch.empty((0,6))
    b=torch.cat(boxes)
    if not len(b):return b
    keep=batched_nms(b[:,:4],b[:,4],b[:,5],.7)[:300]
    return b[keep]


def save(path,data):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True)
    a=p.parse_args();root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    lock=open(out/'.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'status.json').exists():raise RuntimeError('Existing diagnostic: inspect first')
    save(out/'status.json',{'status':'RUNNING','pid':os.getpid()})
    try:
        weights=root/f'experiments/lumen_mamba/results/baseline_1536_b2_30ep_s{a.seed}/weights/best.pt'
        data=Path('/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml')
        sha=hashlib.sha256(weights.read_bytes()).hexdigest()
        images=split_images(data,'val');model=YOLO(weights)
        spec=importlib.util.spec_from_file_location('shared',root/'scripts/score_predictions.py');scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        base={'model':str(weights),'data_yaml':str(data),'split':'val','imgsz':1536,'conf':.001,'nms_iou':.7,'names':model.names,'ultralytics':ultralytics.__version__,
              'params':sum(p.numel() for p in model.model.parameters()),'seed':a.seed,'weights_sha256':sha,'tile_original_pixels':640,'stride_original_pixels':512,'max_det':300,
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'physical_gpu':os.getenv('CUDA_VISIBLE_DEVICES')}
        save(out/'manifest.json',base)
        summary={}
        for mode in ['full','tiled_plus_full']:
            start=time.perf_counter();rows=[];calls=0
            for idx,path in enumerate(images):
                def predict(source):
                    result=model.predict(source,conf=.001,iou=.7,imgsz=1536,verbose=False,max_det=300)[0]
                    return result.boxes.data.detach().float().cpu() if result.boxes is not None else torch.empty((0,6))
                # Both arms share the same full-image path and native prediction defaults.
                full=predict(str(path));calls+=1
                if mode=='full':boxes=full
                else:
                    im=cv2.imread(str(path))
                    if im is None:raise RuntimeError(f'Cannot read {path}')
                    h,w=im.shape[:2];parts=[full]
                    for y in origins(h):
                        for x in origins(w):
                            tile=np.ascontiguousarray(im[y:min(y+640,h),x:min(x+640,w)])
                            b=predict(tile);calls+=1;parts.append(shift_clip(b,x,y,w,h))
                    boxes=merge(parts)
                rows.append({'path':str(path),'boxes':boxes.tolist()})
                if (idx+1)%100==0:print(mode,idx+1,'/',len(images),flush=True)
            meta=dict(base,mode=mode,ms_per_image=1000*(time.perf_counter()-start)/len(images),predict_calls=calls)
            payload={'meta':meta,'images':rows};save(out/f'{mode}_predictions.json',payload)
            result=scorer.score(payload);result['seed']=a.seed;result['context_transform']=mode;result['provenance'].update(meta)
            if mode=='full':
                ref=json.loads((weights.parent.parent/'val_shared/metrics_scorer.json').read_text())['metrics']
                delta=max(abs(ref['map50']-result['metrics']['map50']),abs(ref['ap_by_bucket_cls']['tiny']-result['metrics']['ap_by_bucket_cls']['tiny']))
                if delta>1e-4:raise RuntimeError(f'Full control mismatch {delta}')
            save(out/f'{mode}_metrics.json',result)
            summary[mode]={'tiny':result['metrics']['ap_by_bucket_cls']['tiny'],'map50':result['metrics']['map50'],'ms_per_image_shared':meta['ms_per_image']}
            print('DONE',mode,summary[mode],flush=True)
        assert sha==hashlib.sha256(weights.read_bytes()).hexdigest()
        save(out/'summary.json',summary);save(out/'status.json',{'status':'SUCCESS','finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    except BaseException as e:
        save(out/'status.json',{'status':'FAILED','error':repr(e)});raise

if __name__=='__main__':main()
