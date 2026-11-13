"""Self-contained FCOS-Lite head and protocol utilities."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

class FCOSLiteHead(nn.Module):
    def __init__(self, embed_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.proj = nn.Conv2d(embed_dim, hidden, 1)
        self.refine = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
                                    nn.Conv2d(hidden, hidden, 1), nn.GELU())
        self.hm, self.ltrb = nn.Conv2d(hidden, 1, 1), nn.Conv2d(hidden, 4, 1)
        nn.init.constant_(self.hm.bias, -2.19)
    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, count, channels = tokens.shape; side = math.isqrt(count)
        if side * side != count: raise ValueError(f"patch-token count is not square: {count}")
        x = tokens.transpose(1, 2).reshape(batch, channels, side, side)
        x = self.refine(F.interpolate(self.proj(x), scale_factor=4, mode="bilinear", align_corners=False))
        return {"hm": self.hm(x), "ltrb": F.softplus(self.ltrb(x))}

def _gaussian(hm: torch.Tensor, x: int, y: int) -> None:
    left, right, top, bottom = max(0, x-1), min(hm.shape[1], x+2), max(0, y-1), min(hm.shape[0], y+2)
    yy, xx = torch.meshgrid(torch.arange(top, bottom, device=hm.device),
                            torch.arange(left, right, device=hm.device), indexing="ij")
    hm[top:bottom, left:right] = torch.maximum(hm[top:bottom, left:right],
                                               torch.exp(-((xx-x)**2+(yy-y)**2)/2))

def dense_loss(pred: dict[str, torch.Tensor], boxes: list[torch.Tensor], size: int) -> torch.Tensor:
    logits = pred["hm"]; batch, _, height, width = logits.shape; sx, sy = size/width, size/height
    target = torch.zeros_like(logits); ltrb = torch.zeros((batch, 4, height, width), device=logits.device)
    positive = torch.zeros((batch, height, width), dtype=torch.bool, device=logits.device)
    for index, rows in enumerate(boxes):
        for x, y, w, h in rows.tolist():
            cx, cy = x+w/2, y+h/2; gx, gy = min(width-1, int(cx/sx)), min(height-1, int(cy/sy))
            if gx < 0 or gy < 0: continue
            _gaussian(target[index, 0], gx, gy)
            anchor_x, anchor_y = (gx+.5)*sx, (gy+.5)*sy
            distances = torch.tensor(
                [anchor_x-x, anchor_y-y, x+w-anchor_x, y+h-anchor_y], device=logits.device
            )
            if (distances < 0).any():
                continue
            ltrb[index, :, gy, gx] = distances / torch.tensor([sx, sy, sx, sy], device=logits.device)
            positive[index, gy, gx] = True
    probability = logits.sigmoid(); peaks, negatives = target.eq(1), target.lt(1)
    loss = (-(1-probability).pow(2)*probability.clamp_min(1e-6).log()*peaks
            -probability.pow(2)*(1-probability).clamp_min(1e-6).log()*negatives*(1-target).pow(4)).sum()
    loss = loss / peaks.sum().clamp_min(1)
    if positive.any():
        mask = positive.unsqueeze(1).expand_as(pred["ltrb"])
        loss = loss + F.smooth_l1_loss(pred["ltrb"][mask], ltrb[mask])
    return loss

def decode(pred: dict[str, torch.Tensor], size: int, topk: int, threshold: float) -> list[dict]:
    hm = pred["hm"].sigmoid(); hm *= F.max_pool2d(hm, 3, 1, 1).eq(hm)
    batch, _, height, width = hm.shape; scores, locations = hm.flatten(1).topk(min(topk, height*width), 1)
    ys, xs = locations//width, locations%width; sx, sy = size/width, size/height
    cx, cy = (xs.float()+.5)*sx, (ys.float()+.5)*sy
    distances = pred["ltrb"].flatten(2).gather(2, locations.unsqueeze(1).expand(-1, 4, -1))
    boxes = torch.stack((cx-distances[:,0]*sx, cy-distances[:,1]*sy,
                         cx+distances[:,2]*sx, cy+distances[:,3]*sy), 2)
    result=[]
    for index in range(batch):
        keep=scores[index]>=threshold
        result.append({"boxes":boxes[index,keep].detach().cpu(), "scores":scores[index,keep].detach().cpu(),
                       "labels":torch.zeros(int(keep.sum()), dtype=torch.long)})
    return result

def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes): return np.zeros(0, dtype=np.float32)
    inter=np.prod(np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0),1)
    a=max(0,box[2]-box[0])*max(0,box[3]-box[1]); b=np.prod(np.maximum(boxes[:,2:]-boxes[:,:2],0),1)
    return inter/np.maximum(a+b-inter,1e-9)

def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    order=scores.argsort()[::-1]; kept=[]
    while len(order):
        current=int(order[0]); kept.append(current)
        if len(order)==1: break
        order=order[1:][box_iou(boxes[current],boxes[order[1:]])<=threshold]
    return np.asarray(kept,dtype=np.int64)

def detection_map(predictions: list[dict], targets: list[dict]) -> dict[str,float]:
    ground={i:t["boxes"].numpy() for i,t in enumerate(targets)}; total=sum(map(len,ground.values())); detections=[]
    for i,prediction in enumerate(predictions):
        detections += [(float(s),i,b) for b,s in zip(prediction["boxes"].numpy(),prediction["scores"].numpy())]
    detections.sort(reverse=True,key=lambda row:row[0])
    if total == 0:
        return {"mAP_50_95":None,"AP50":None,"AP75":None,"ap_defined":False,"ground_truth_boxes":0}
    means={}
    for threshold in np.arange(.5,1,.05):
        used={i:np.zeros(len(rows),dtype=bool) for i,rows in ground.items()}; tp=[]; fp=[]
        for _,image_id,box in detections:
            ious=box_iou(box,ground[image_id]); eligible=np.flatnonzero((ious>=threshold)&~used[image_id])
            best=int(eligible[np.argmax(ious[eligible])]) if len(eligible) else -1
            hit=best>=0
            tp.append(float(hit)); fp.append(float(not hit))
            if hit: used[image_id][best]=True
        tp,fp=np.cumsum(tp),np.cumsum(fp); recall=tp/max(1,total); precision=tp/np.maximum(tp+fp,1e-9)
        means[round(float(threshold),2)]=float(np.mean([precision[recall>=r].max() if np.any(recall>=r) else 0 for r in np.linspace(0,1,101)]))
    return {"mAP_50_95":float(np.mean(list(means.values()))),"AP50":means[.5],"AP75":means[.75],"ap_defined":True,"ground_truth_boxes":total}

def point_metrics(predictions: list[dict], targets: list[dict], radius: float) -> dict[str,float]:
    tp=fp=fn=0; errors=[]
    for prediction,target in zip(predictions,targets):
        pb=prediction["boxes"].numpy(); tb=target["boxes"].numpy(); pc=(pb[:,:2]+pb[:,2:])/2; tc=(tb[:,:2]+tb[:,2:])/2
        used=np.zeros(len(tc),dtype=bool)
        for center in pc:
            distance=np.linalg.norm(tc-center,axis=1) if len(tc) else np.empty(0); distance[used]=np.inf
            match=int(distance.argmin()) if len(distance) else -1
            if match>=0 and distance[match]<=radius: tp+=1; used[match]=True
            else: fp+=1
        fn+=int((~used).sum()); errors.append(abs(len(pc)-len(tc)))
    precision=tp/max(1,tp+fp); recall=tp/max(1,tp+fn)
    return {"point_precision":precision,"point_recall":recall,"point_f1":2*precision*recall/max(1e-12,precision+recall),"count_mae":float(np.mean(errors))}
