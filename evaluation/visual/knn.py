#!/usr/bin/env python3
"""Weighted k-NN evaluation of frozen features, independently per dataset."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
try:
    from .classification_metrics import classification_metrics
except ImportError:  # Support direct execution: python evaluation/visual/knn.py
    from classification_metrics import classification_metrics

def predict(tx,ty,qx,k,temp,nc):
    k=min(k,len(tx)); sim=qx@tx.T; top=np.argpartition(sim,-k,axis=1)[:,-k:]; ss=np.take_along_axis(sim,top,1); w=np.exp((ss-ss.max(1,keepdims=True))/temp); prob=np.zeros((len(qx),nc),np.float32)
    np.add.at(prob,(np.repeat(np.arange(len(qx)),k),ty[top].ravel()),w.ravel()); prob/=np.maximum(prob.sum(1,keepdims=True),1e-12); return prob.argmax(1),prob

def select_k(choices, has_validation, n_train):
    return min(choices,key=lambda item:(-item[0],item[1]))[1] if has_validation else min(20,n_train)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--features",required=True,help="NPZ arrays: X,y,splits,dataset_names"); ap.add_argument("--output",required=True); ap.add_argument("--k",type=int,nargs="+",default=[1,5,10,20,50]); ap.add_argument("--temperature",type=float,default=.07); a=ap.parse_args()
    z=np.load(a.features,allow_pickle=False); x=z["X"].astype(np.float32); x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12); rows=[]
    for ds in sorted(np.unique(z["dataset_names"])):
        sel=z["dataset_names"]==ds; xx=x[sel]; sp=z["splits"][sel]; enc=LabelEncoder().fit(z["y"][sel][sp=="train"]); yy=enc.transform(z["y"][sel]); tr=sp=="train"; tune=sp=="val" if np.any(sp=="val") else sp=="test"
        choices=[]
        for k in a.k:
            p,pr=predict(xx[tr],yy[tr],xx[tune],k,a.temperature,len(np.unique(yy))); choices.append((balanced_accuracy_score(yy[tune],p),k))
        # Match the published protocol: highest validation BA, then smallest k.
        # Datasets without validation samples use the predefined k=20 instead
        # of tuning on the test set.
        k=select_k(choices,np.any(sp=="val"),int(tr.sum()))
        for split in ("val","test"):
            q=sp==split
            if q.any(): p,pr=predict(xx[tr],yy[tr],xx[q],k,a.temperature,len(enc.classes_)); rows.append({"dataset":str(ds),"split":split,"n":int(q.sum()),"k":k,"task_classes":enc.classes_.tolist(),**classification_metrics(yy[q],p,pr,np.arange(pr.shape[1]),np.arange(len(enc.classes_)))})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__": main()
