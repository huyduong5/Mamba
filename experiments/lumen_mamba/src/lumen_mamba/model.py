"""YOLO26 graph adapter. Tested API: ultralytics 8.4.175."""
import copy
import torch
from ultralytics.nn.tasks import DetectionModel
from .blocks import ContextAdapter, tiny_nwd


class AdditiveNWD(torch.nn.Module):
    def __init__(self, base, coefficient):
        super().__init__()
        self.base, self.coefficient = base, coefficient

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        box, other = self.base(pred_dist, pred_bboxes, anchor_points, target_bboxes,
                              target_scores, target_scores_sum, fg_mask, imgsz, stride)
        def xywh(b):
            return torch.cat(((b[..., :2]+b[..., 2:])/2, b[..., 2:]-b[..., :2]), -1)
        extra = tiny_nwd(xywh((pred_bboxes*stride)[fg_mask]),
                         xywh((target_bboxes*stride)[fg_mask]), target_scores[fg_mask].sum(-1))
        return box + self.coefficient*extra, other


class LumenModel(DetectionModel):
    def __init__(self, cfg='yolo26n.yaml', ch=3, nc=4, verbose=False, lumen=None):
        # Base constructor performs stride inference before adapter exists.
        super().__init__(cfg, ch, nc, verbose)
        self.lumen_config = copy.deepcopy(lumen or {})
        self.fine_index, self.coarse_index = 4, 6
        if self.model[15].f != [-1, 4] or self.model[12].f != [-1, 6]:
            raise ValueError('Unsupported graph: expected YOLO26n F3/F4 at 4/6')
        mode = self.training
        self.eval()
        with torch.no_grad():
            z=torch.zeros(1,ch,64,64); channels={}
            for i,layer in enumerate(self.model[:7]):
                if layer.f != -1: raise ValueError('Unsupported backbone graph')
                z=layer(z);channels[i]=z.shape[1]
        self.train(mode)
        backend=self.lumen_config.get('backend','mamba2')
        self.lumen_adapter = None if backend=='baseline' else ContextAdapter(
            channels[4],channels[6],self.lumen_config.get('hidden',64),backend)
        self.save=sorted(set(self.save)|{4,6})

    def _predict_once(self, x, profile=False, embed=None):
        if not hasattr(self,'lumen_adapter') or self.lumen_adapter is None:
            return super()._predict_once(x,profile,embed)
        if profile or embed:
            raise ValueError('Use lumen profile command; embedding API unsupported')
        y=[]
        for layer in self.model:
            if layer.f != -1:
                x=y[layer.f] if isinstance(layer.f,int) else [x if j==-1 else y[j] for j in layer.f]
            x=layer(x)
            y.append(x if layer.i in self.save else None)
            if layer.i==self.coarse_index:
                # Modify only the F3 skip used by the neck; F4/F5 stay unchanged.
                y[self.fine_index]=self.lumen_adapter(y[self.fine_index],x)
        return x

    def init_criterion(self):
        criterion=super().init_criterion()
        coefficient=getattr(self,'lumen_config',{}).get('nwd_lambda',0.)
        if coefficient:
            count=0
            for part in [criterion]+[getattr(criterion,k,None) for k in ('one2many','one2one')]:
                if part is not None and hasattr(part,'bbox_loss'):
                    part.bbox_loss=AdditiveNWD(part.bbox_loss,coefficient);count+=1
            if not count: raise RuntimeError('No native bbox criterion found')
        return criterion
