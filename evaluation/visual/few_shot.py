#!/usr/bin/env python3
"""Class-balanced few-shot nearest-prototype probes on frozen features."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--features",required=True,help="NPZ arrays: X,y,splits,dataset_names"); ap.add_argument("--output",required=True); ap.add_argument("--shots",type=int,nargs="+",default=[1,2,4,8,16]); ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44,45,46]); a=ap.parse_args()
    z=np.load(a.features,allow_pickle=False); out=[]
    for ds in sorted(np.unique(z["dataset_names"])):
        use=z["dataset_names"]==ds; x=normalize(z["X"][use].astype(np.float32,copy=False)); labels=z["y"][use]; sp=z["splits"][use]; enc=LabelEncoder().fit(labels[sp=="train"]); y=enc.transform(labels); train=np.flatnonzero(sp=="train"); test=np.flatnonzero(sp=="test")
        for shots in a.shots:
            for seed in a.seeds:
                rng=np.random.default_rng(seed); prototypes=[]; support_counts=[]
                for c in range(len(enc.classes_)):
                    candidates=train[y[train]==c]; count=min(shots,len(candidates)); chosen=rng.choice(candidates,count,replace=False)
                    prototype=x[chosen].mean(0,dtype=np.float32); prototype/=max(float(np.linalg.norm(prototype)),1e-12)
                    prototypes.append(prototype); support_counts.append(count)
                pred=(x[test]@np.stack(prototypes).T).argmax(1)
                out.append({"dataset":str(ds),"shots_per_class":shots,"seed":seed,"n_train":sum(support_counts),"n_test":len(test),"capped_classes":sum(c<shots for c in support_counts),"task_classes":enc.classes_.tolist(),"accuracy":float(accuracy_score(y[test],pred)),"balanced_accuracy":float(balanced_accuracy_score(y[test],pred)),"macro_f1":float(f1_score(y[test],pred,labels=np.arange(len(enc.classes_)),average="macro",zero_division=0))})
    # Mean/std over seeds are retained beside raw runs.
    summary=[]
    for key in sorted({(r["dataset"],r["shots_per_class"]) for r in out}):
        group = [row for row in out if (row["dataset"], row["shots_per_class"]) == key]
        record = {"dataset": key[0], "shots_per_class": key[1], "capped_classes": group[0]["capped_classes"]}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            values = [row[metric] for row in group]
            record[f"{metric}_mean"] = float(np.mean(values))
            record[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(record)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps({"runs":out,"summary":summary},indent=2,allow_nan=False)+"\n")
if __name__=="__main__": main()
