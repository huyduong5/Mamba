"""Disposable synthetic train/reload test; never reports research accuracy."""
import json
import os
import tempfile
from pathlib import Path
import subprocess
import sys
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO
from lumen_mamba.model import LumenModel

torch.set_num_threads(2)
root=Path(tempfile.mkdtemp(prefix='lumen-integration-'))
for split in ['train','val']:
 for i in range(4):
  (root/'images'/split).mkdir(parents=True,exist_ok=True)
  (root/'labels'/split).mkdir(parents=True,exist_ok=True)
  image=Image.new('RGB',(64,64));ImageDraw.Draw(image).rectangle((24,24,40,40),fill='red')
  image.save(root/'images'/split/f'{i}.png')
  (root/'labels'/split/f'{i}.txt').write_text('2 0.5 0.5 0.25 0.25\n')
data=root/'data.yaml';data.write_text(f'path: {root}\ntrain: images/train\nval: images/val\nnames: ["off", "green", "red", "yellow"]\n')
cfg=root/'config.json';cfg.write_text(json.dumps({'base':'yolo26n','backend':os.environ.get('LUMEN_TEST_BACKEND','cnn_control'),'hidden':32,'nwd_lambda':0.1}))
# A local random checkpoint avoids downloading weights in a code smoke test.
y=YOLO('yolo26n.yaml');weights=root/'initial.pt';y.save(weights)
cmd=[sys.executable,'-m','lumen_mamba.train','--config',str(cfg),'--data',str(data),
 '--weights',str(weights),'--output',str(root/'run'),'--device',os.environ.get('LUMEN_TEST_DEVICE','cpu'),'--epochs','1',
 '--imgsz','64','--batch','2','--workers','0','--no-amp']
subprocess.run(cmd,check=True)
loaded=YOLO(root/'run/weights/best.pt')
assert isinstance(loaded.model,LumenModel)
assert loaded.model.lumen_config['nwd_lambda']==0.1
loaded.predict(torch.rand(1,3,64,64),verbose=False,imgsz=64)
subprocess.run([sys.executable,'-m','lumen_mamba.evaluate','--weights',str(root/'run/weights/best.pt'),
 '--data',str(data),'--output',str(root/'eval'),'--device',os.environ.get('LUMEN_TEST_DEVICE','cpu'),'--imgsz','64'],check=True)
print('INTEGRATION PASS',root)
