#!/usr/bin/env python3
"""Frozen-backbone linear evaluation for CSV classification manifests."""
from __future__ import annotations

import argparse, csv, json, random, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from cyto_runtime import load_backbone
from cyto_runtime.preprocessing import build_classification_preprocess
try:
    from .classification_metrics import classification_metrics
except ImportError:  # Support direct execution: python evaluation/visual/linear.py
    from classification_metrics import classification_metrics

# Some benchmark JPEGs contain valid pixels followed by a truncated tail.  The
# frozen feature cache and the published protocol decode these files with PIL's
# standard tolerant mode, so direct-image evaluation must do the same.
ImageFile.LOAD_TRUNCATED_IMAGES = True

TRANSFORM = build_classification_preprocess()

class Images(Dataset):
    def __init__(self, rows, root): self.rows, self.root = rows, Path(root)
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r=self.rows[i]; p=Path(r["image_path"]); p=p if p.is_absolute() else self.root/p
        return TRANSFORM(Image.open(p).convert("RGB")), i

def backbone(path):
    return load_backbone(path)

@torch.inference_mode()
def features(model, rows, root, device, batch, workers):
    out=np.empty((len(rows),int(model.embed_dim)),np.float32)
    for x,idx in DataLoader(Images(rows,root),batch_size=batch,num_workers=workers):
        z=model.forward_features(x.to(device))["x_norm_clstoken"].cpu().numpy(); out[idx.numpy()]=z
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--weights",type=Path,default=Path(__file__).resolve().parents[2]/"weights/CELIA_visual.pth"); ap.add_argument("--manifest",required=True); ap.add_argument("--image-root",default=".")
    ap.add_argument("--output",required=True); ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--batch-size",type=int,default=64); ap.add_argument("--workers",type=int,default=4); a=ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    with open(a.manifest,newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    required={"image_path","label","split","dataset_name"}; assert rows and required<=set(rows[0]), f"required columns: {sorted(required)}"
    x=features(backbone(a.weights).to(a.device),rows,a.image_root,a.device,a.batch_size,a.workers); results=[]
    for ds in sorted({r["dataset_name"] for r in rows}):
        ids=np.array([i for i,r in enumerate(rows) if r["dataset_name"]==ds]); splits=np.array([rows[i]["split"] for i in ids]); labels=np.asarray([rows[i]["label"] for i in ids]); enc=LabelEncoder().fit(labels[splits=="train"])
        unknown=sorted(set(labels)-set(enc.classes_));
        if unknown: raise ValueError(f"{ds}: labels absent from train: {unknown}")
        y=enc.transform(labels)
        tr=splits=="train"; n=min(256,x.shape[1],max(1,tr.sum()-1))
        reducer=PCA(n_components=n,random_state=42).fit(x[ids][tr])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning); clf=LogisticRegression(C=1,max_iter=500,solver="lbfgs",random_state=42).fit(reducer.transform(x[ids][tr]),y[tr])
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        for split in ("val","test"):
            keep=splits==split
            if keep.any():
                prob=clf.predict_proba(reducer.transform(x[ids][keep])); pred=clf.classes_[prob.argmax(1)]
                results.append({"dataset":ds,"split":split,"n":int(keep.sum()),"n_classes":len(enc.classes_),"task_classes":enc.classes_.tolist(),"converged":converged,"lr_n_iter":clf.n_iter_.tolist(),**classification_metrics(y[keep],pred,prob,clf.classes_,np.arange(len(enc.classes_)))})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__": main()
