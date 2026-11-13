#!/usr/bin/env python3
"""Extract CELIA CLS and patch embeddings for one image."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
from cyto_runtime import build_classification_preprocess, load_backbone  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output NPZ path")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/CELIA_visual.pth")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from cyto_runtime.loaders import resolve_device

    device = resolve_device(args.device)
    model = load_backbone(args.weights).to(device).eval()
    with Image.open(args.image) as image:
        pixels = build_classification_preprocess()(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        features = model.forward_features(pixels)
    cls = features["x_norm_clstoken"].float().cpu().numpy()
    patches = features["x_norm_patchtokens"].float().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        cls_embedding=cls,
        patch_embeddings=patches,
        image_path=np.asarray(str(args.image)),
        preprocessing=np.asarray("resize_224_bilinear_antialias_imagenet"),
    )
    print(json.dumps({"output": str(args.output), "cls_shape": list(cls.shape), "patch_shape": list(patches.shape)}))


if __name__ == "__main__":
    main()
