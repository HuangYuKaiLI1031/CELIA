#!/usr/bin/env python3
"""Rank an arbitrary concept table for one image with CELIA alignment weights."""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"runtime"))
from cyto_runtime import build_alignment_zero_shot_preprocess,load_alignment_model  # noqa: E402
from run_alignment_eval import encode_texts  # noqa: E402

def read_concepts(path:Path,text_field:str)->dict[str,list[str]]:
    with path.open(encoding="utf-8-sig",newline="") as handle:rows=list(csv.DictReader(handle))
    buckets=defaultdict(set)
    for row in rows:
        concept=(row.get("concept_id") or "").strip();text=(row.get(text_field) or row.get("canonical_label") or "").strip()
        if not concept or not text:raise ValueError(f"each row needs concept_id and {text_field} (or canonical_label)")
        buckets[concept].add(text)
    if not buckets:raise ValueError("concept table is empty")
    return {key:sorted(value) for key,value in buckets.items()}

def main()->None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--image",type=Path,required=True);parser.add_argument("--concepts",type=Path,required=True);parser.add_argument("--output",type=Path,required=True);parser.add_argument("--text-field",default="caption_diagnostic");parser.add_argument("--top-k",type=int,default=5);parser.add_argument("--device",default="auto");args=parser.parse_args()
    buckets=read_concepts(args.concepts,args.text_field);model,tokenizer=load_alignment_model(ROOT,args.device);device=next(model.parameters()).device
    with Image.open(args.image) as handle:pixels=build_alignment_zero_shot_preprocess()(handle.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():features,_,_=model.visual_model(pixels);image_feature=F.normalize(features.float(),dim=-1).cpu()[0]
    concepts=sorted(buckets);prototypes=[]
    for concept in concepts:
        embeddings=encode_texts(model,tokenizer,buckets[concept],device);prototypes.append(F.normalize(embeddings.mean(0),dim=0))
    scores=image_feature@torch.stack(prototypes).T;order=scores.argsort(descending=True)[:max(1,min(args.top_k,len(concepts)))]
    result={"model":"CELIA","image":str(args.image),"n_concepts":len(concepts),"predictions":[{"rank":rank+1,"concept_id":concepts[int(index)],"score":float(scores[index])} for rank,index in enumerate(order)]}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
