#!/usr/bin/env python3
"""Extract frozen CELIA CLS features for kNN, few-shot, and custom downstream evaluation."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
from cyto_runtime import load_backbone  # noqa: E402
from cyto_runtime.preprocessing import build_classification_preprocess  # noqa: E402

# Match direct linear-probe decoding.  No sample is silently skipped.
ImageFile.LOAD_TRUNCATED_IMAGES = True
TRANSFORM = build_classification_preprocess()


class Images(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path) -> None:
        self.rows, self.root = rows, root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path = Path(self.rows[index]["image_path"])
        path = path if path.is_absolute() else self.root / path
        return TRANSFORM(Image.open(path).convert("RGB")), index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[2] / "weights/CELIA_visual.pth")
    parser.add_argument("--manifest", required=True, help="CSV columns: image_path,label,split,dataset_name")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dataset", help="optionally extract one dataset only")
    args = parser.parse_args()
    with Path(args.manifest).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.dataset:
        rows = [row for row in rows if row.get("dataset_name") == args.dataset]
    required = {"image_path", "label", "split", "dataset_name"}
    if not rows or not required <= set(rows[0]):
        parser.error(f"manifest requires columns: {sorted(required)}")
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    model = load_backbone(args.weights).to(args.device)
    features = np.empty((len(rows), int(model.embed_dim)), np.float32)
    loader = DataLoader(Images(rows, Path(args.image_root)), args.batch_size, num_workers=args.workers)
    with torch.inference_mode():
        for images, indices in loader:
            output = model.forward_features(images.to(args.device))["x_norm_clstoken"].float().cpu().numpy()
            features[indices.numpy()] = output
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        X=features,
        y=np.asarray([row["label"] for row in rows]),
        splits=np.asarray([row["split"] for row in rows]),
        dataset_names=np.asarray([row["dataset_name"] for row in rows]),
        sample_ids=np.asarray([row.get("sample_id", row["image_path"]) for row in rows]),
        image_paths=np.asarray([row["image_path"] for row in rows]),
        decode_policy=np.asarray("PIL_LOAD_TRUNCATED_IMAGES_TRUE"),
        preprocessing=np.asarray("resize_224_bilinear_antialias_imagenet"),
        model_name=np.asarray("CELIA"),
        checkpoint_path=np.asarray(str(getattr(model, "checkpoint_path", args.weights or "release default"))),
    )


if __name__ == "__main__":
    main()
