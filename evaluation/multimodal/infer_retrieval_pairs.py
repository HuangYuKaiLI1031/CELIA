#!/usr/bin/env python3
"""Export the cosine-similarity matrix for paired retrieval examples."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
from cyto_runtime import build_multimodal_preprocess, load_alignment_model  # noqa: E402


def read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"pair_id", "image_path", "full_caption"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"pairs CSV must contain: {sorted(required)}")
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    rows = read_pairs(args.pairs)
    model, tokenizer = load_alignment_model(ROOT, args.device)
    device = next(model.parameters()).device
    transform = build_multimodal_preprocess()
    pixels = []
    for row in rows:
        with Image.open(args.image_root / row["image_path"]) as image:
            pixels.append(transform(image.convert("RGB")))
    image_features, _, _ = model.visual_model(torch.stack(pixels).to(device))
    image_features = F.normalize(image_features.float(), dim=-1)
    tokens = {key: value.to(device) for key, value in tokenizer.tokenize([r["full_caption"] for r in rows]).items()}
    text_features = F.normalize(model.text_model(tokens, head="robust").float(), dim=-1)
    similarities = (image_features @ text_features.T).cpu()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_pair_id", *[f"text_{row['pair_id']}" for row in rows]]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, scores in zip(rows, similarities):
            output = {"image_pair_id": row["pair_id"]}
            output.update({f"text_{item['pair_id']}": float(score) for item, score in zip(rows, scores)})
            writer.writerow(output)
    print(f"saved {len(rows)} x {len(rows)} similarity matrix: {args.output}")


if __name__ == "__main__":
    main()
