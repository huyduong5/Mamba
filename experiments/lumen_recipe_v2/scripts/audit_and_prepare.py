"""Read only source splits; prepare a TRAIN-only memorization diagnostic."""
import hashlib,json,math,random
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from PIL import Image
import yaml
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/mnt/data8tb/huydq/datasets/bosch')
OUT=ROOT/'artifacts';OUT.mkdir(exist_ok=True)
report={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'splits':{},'limitations':['Exact byte hashes do not detect near duplicates.','Sequence independence requires split metadata audit; filename disjointness alone is insufficient.']}
records={};hashes={};errors=[]
for split,file in [('train','train_tune.txt'),('val','val_seq.txt')]:
 paths=[Path(s.strip()).resolve() for s in (DATA/'splits'/file).read_text().splitlines() if s.strip()]
 counts=Counter();buckets=Counter();rows=[];hashes[split]={}
 for p in paths:
  digest=hashlib.sha256(p.read_bytes()).hexdigest();hashes[split].setdefault(digest,[]).append(str(p))
  with Image.open(p) as im:w,h=im.size
  label=Path(str(p).replace('/images/','/labels/')).with_suffix('.txt')
  classes=set()
  if not label.exists():errors.append({'file':str(label),'error':'missing label'});continue
  for line in label.read_text().splitlines():
   try:
    c,x,y,bw,bh=map(float,line.split());assert c.is_integer() and 0<=c<4 and all(math.isfinite(v) for v in [x,y,bw,bh]) and 0<=x<=1 and 0<=y<=1 and 0<bw<=1 and 0<bh<=1
   except Exception:errors.append({'file':str(label),'line':line});continue
   counts[int(c)]+=1;classes.add(int(c));size=math.sqrt(bw*w*bh*h);buckets['lt16' if size<16 else '16to32' if size<32 else 'ge32']+=1
  rows.append({'image':str(p),'classes':sorted(classes)})
 records[split]=rows
 report['splits'][split]={'images':len(paths),'unique_paths':len(set(paths)),'class_instances':dict(counts),'original_pixel_sqrt_area':dict(buckets),'background_images':sum(not r['classes'] for r in rows),'list_sha256':hashlib.sha256((DATA/'splits'/file).read_bytes()).hexdigest()}
report['path_overlap']=sorted(set(r['image'] for r in records['train'])&set(r['image'] for r in records['val']))
report['exact_content_overlap']=[{'train':hashes['train'][k],'val':hashes['val'][k]} for k in sorted(hashes['train'].keys()&hashes['val'].keys())]
report['label_errors']=errors
(OUT/'data_audit.json').write_text(json.dumps(report,indent=2))
assert not errors and not report['path_overlap'] and not report['exact_content_overlap'],'Audit failed; inspect data_audit.json'
# Fixed selection covers every available class; never selects from validation.
rng=random.Random(20261106);pool=records['train'].copy();rng.shuffle(pool);chosen=[]
for c in [3,0,2,1]:
 candidates=[r for r in pool if c in r['classes'] and r not in chosen]
 chosen.extend(candidates[:8])
for r in pool:
 if len(chosen)>=32:break
 if r['classes'] and r not in chosen:chosen.append(r)
assert len(chosen)==32 and set().union(*(set(r['classes']) for r in chosen))=={0,1,2,3}
subset=OUT/'memorize_train32.txt';subset.write_text('\n'.join(r['image'] for r in chosen)+'\n')
(OUT/'memorize_train32.yaml').write_text(yaml.safe_dump({'path':str(DATA),'train':str(subset),'val':str(subset),'nc':4,'names':{0:'off',1:'green',2:'red',3:'yellow'}}))
(OUT/'subset_manifest.json').write_text(json.dumps({'purpose':'TRAIN memorization only; not independent validation; not reportable benchmark','seed':20261106,'selection':chosen},indent=2))
print(json.dumps(report,indent=2))
