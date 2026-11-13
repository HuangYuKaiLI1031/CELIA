#!/usr/bin/env python3
"""Frozen CELIA backbone + 1x1 binary segmentation probe."""
from __future__ import annotations
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode
from cyto_runtime import load_backbone

MEAN=(.485,.456,.406); STD=(.229,.224,.225)
def load_rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip() and json.loads(x).get("usable",True)]
def mask_path(root,r):
    if r.get("mask_path"):
        value = Path(r["mask_path"])
        return value if value.is_absolute() else Path(root) / value
    image=Path(r["image_path"]); dataset=r.get("dataset_name")
    if dataset in {"APACS23","CCAGT"} and image.is_absolute():
        data_root=next((p for p in image.parents if p.name=="test_cohort"),None)
        if data_root is None: raise ValueError(f"cannot locate test_cohort root: {image}")
        return data_root/"cytology_project"/"raster_masks"/dataset/f"{image.stem}.png"
    raise ValueError(f"Missing mask path for {image}")
def letterbox(im,size,nearest=False):
    w,h=im.size; scale=min(size/w,size/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale)); mode=InterpolationMode.NEAREST if nearest else InterpolationMode.BICUBIC
    x=TF.pil_to_tensor(TF.resize(im,[nh,nw],interpolation=mode)); left,top=(size-nw)//2,(size-nh)//2
    return TF.pad(x,[left,top,size-nw-left,size-nh-top],fill=0)

class Masks(Dataset):
    def __init__(self, rows,root,size,split):
        self.root,self.size=Path(root),size; grouped=defaultdict(list)
        for r in rows:
            if r["split"] != split: continue
            if r.get("dataset_name") != "CCEDD":
                try:
                    with Image.open(mask_path(self.root,r)) as mask: mask.verify()
                except (OSError, ValueError) as error:
                    raise RuntimeError(f"invalid mask for {r['image_path']}: {r.get('mask_path', '')}") from error
            grouped[r["image_path"]].append(r)
        self.items=sorted(grouped.items())
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        ip,rows=self.items[i]; image=Image.open(self.root/ip).convert("RGB"); w,h=image.size; mask=np.zeros((h,w),np.uint8)
        if rows[0].get("dataset_name") == "CCEDD":
            image_path = Path(ip)
            resolved_image = image_path if image_path.is_absolute() else self.root / image_path
            annotation = resolved_image.parent.parent / "json" / f"{image_path.stem}.json"
            payload = json.loads(annotation.read_text(encoding="utf-8"))
            canvas = Image.new("L", (w, h), 0); draw = ImageDraw.Draw(canvas); count = 0
            for shape in payload.get("shapes", []):
                if str(shape.get("label", "")).lower() == "cell" and len(shape.get("points", [])) >= 3:
                    draw.polygon([(float(x), float(y)) for x, y in shape["points"]], fill=1); count += 1
            if not count: raise ValueError(f"no cell polygons: {annotation}")
            mask = np.asarray(canvas, dtype=np.uint8)
        else:
            preferred=[r for r in rows if r.get("source_label")=="bin_mask"] or rows
            for r in preferred:
                m=np.asarray(Image.open(mask_path(self.root,r))); m=np.any(m!=0,axis=-1) if m.ndim==3 else m!=0
                if m.shape!=(h,w): raise ValueError(f"shape mismatch: {r.get('mask_path', '')}")
                mask|=m.astype(np.uint8)
        x=letterbox(image,self.size).float()/255; x=TF.normalize(x,MEAN,STD); y=letterbox(Image.fromarray(mask),self.size,True).squeeze(0).long()
        return x,y

def backbone(path):
    return load_backbone(path)
class Probe(nn.Module):
    def __init__(self,b):
        super().__init__(); self.backbone=b
        conv=nn.Conv2d(1024,2,1); nn.init.normal_(conv.weight,mean=0,std=.01); nn.init.constant_(conv.bias,0)
        self.head=nn.Sequential(nn.Dropout2d(.1),nn.SyncBatchNorm(1024),conv)
    def train(self,mode=True): super().train(mode); self.backbone.eval(); return self
    def forward(self,x):
        with torch.no_grad(): f=self.backbone.get_intermediate_layers(x,n=[23],reshape=True)[0]
        return F.interpolate(self.head(f),x.shape[-2:],mode="bilinear",align_corners=False)
@torch.no_grad()
def evaluate(m,loader,dev):
    m.eval(); inter=torch.zeros(2,dtype=torch.float64); union=inter.clone(); ps=inter.clone(); ts=inter.clone()
    for x,y in loader:
        p=m(x.to(dev)).argmax(1).cpu()
        for c in range(2): pc,yc=p==c,y==c; inter[c]+=(pc&yc).sum(); union[c]+=(pc|yc).sum(); ps[c]+=pc.sum(); ts[c]+=yc.sum()
    iou=inter/union.clamp_min(1); dice=2*inter/(ps+ts).clamp_min(1); return {"mIoU":float(iou.mean()),"foreground_IoU":float(iou[1]),"mean_Dice":float(dice.mean()),"foreground_Dice":float(dice[1])}
def seed_worker(_worker_id):
    # Prevent every image-decoding worker from inheriting the main process's
    # full Torch thread pool and oversubscribing the allocated CPUs.
    torch.set_num_threads(1)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--weights",type=Path,default=Path(__file__).resolve().parents[2]/"weights/CELIA_visual.pth"); ap.add_argument("--manifest",required=True,help="JSONL: image_path, mask_path, split"); ap.add_argument("--image-root",default="."); ap.add_argument("--output-dir",required=True); ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--image-size",type=int,default=384); ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--patience",type=int,default=5); ap.add_argument("--batch-size",type=int,default=2); ap.add_argument("--workers",type=int,default=4); ap.add_argument("--cpu-threads",type=int,default=4); ap.add_argument("--limit-per-split",type=int); a=ap.parse_args(); random.seed(0); torch.manual_seed(0); torch.set_num_threads(a.cpu_threads)
    if a.device.startswith("npu"):
        import torch_npu  # noqa: F401
    rows=load_rows(a.manifest); train=Masks(rows,a.image_root,a.image_size,"train"); val=Masks(rows,a.image_root,a.image_size,"val"); test=Masks(rows,a.image_root,a.image_size,"test")
    if a.limit_per_split:
        train=Subset(train,range(min(a.limit_per_split,len(train)))); val=Subset(val,range(min(a.limit_per_split,len(val)))); test=Subset(test,range(min(a.limit_per_split,len(test))))
    if not len(val): perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(0)).tolist(); n=max(1,round(.1*len(perm))); base=train; val=Subset(base,perm[:n]); train=Subset(base,perm[n:])
    dl=lambda d,shuffle=False:DataLoader(d,a.batch_size,shuffle=shuffle,num_workers=a.workers,worker_init_fn=seed_worker,persistent_workers=a.workers>0); train_loader=dl(train,True); val_loader=dl(val); test_loader=dl(test); model=Probe(backbone(a.weights)).to(a.device); opt=torch.optim.AdamW(model.head.parameters(),lr=1e-3,weight_decay=.01); best=-1; best_epoch=None; state=None; wait=0; history=[]
    for epoch in range(a.epochs):
        model.train(); total=0
        for x,y in train_loader: opt.zero_grad(); loss=F.cross_entropy(model(x.to(a.device)),y.to(a.device)); loss.backward(); opt.step(); total+=float(loss)
        met=evaluate(model,val_loader,a.device); history.append({"epoch":epoch+1,"loss":total/max(1,len(train_loader)),"val":met}); print(f"epoch={epoch+1} loss={history[-1]['loss']:.6f} val_mIoU={met['mIoU']:.6f}",flush=True)
        if met["mIoU"]>best: best=met["mIoU"]; best_epoch=epoch+1; state={k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=a.patience: break
    model.head.load_state_dict(state); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); torch.save(state,out/"best_head.pth"); (out/"results.json").write_text(json.dumps({"model":"CELIA","feature_block":23,"head":"Dropout2d-SyncBatchNorm-Conv1x1","conv_init":"normal_std_0.01_bias_0","best_epoch":best_epoch,"best_val_mIoU":best,"split_sizes":{"train":len(train),"val":len(val),"test":len(test)},"history":history,"test":evaluate(model,test_loader,a.device)},indent=2)+"\n")
if __name__=="__main__": main()
