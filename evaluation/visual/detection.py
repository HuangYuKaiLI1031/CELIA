#!/usr/bin/env python3
"""Frozen-backbone FCOS-Lite detection probe at native image scale."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))

from cyto_runtime import load_backbone
from detection_components import (
    FCOSLiteHead,
    decode,
    dense_loss,
    detection_map,
    nms,
    point_metrics,
)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_SELECTION_SCORE_THRESHOLD = 0.1
DEFAULT_TEST_SCORE_THRESHOLD = 0.1


def tile_starts(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    # Preserve the fixed stride. The final partial tile is black-padded in __getitem__.
    return list(range(0, length, stride))


def read_manifest(path: Path) -> list[dict]:
    """Read either source-level box arrays or per-annotation xywh JSONL."""
    images: dict[tuple[str, str], list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["image_path"], row["split"])
        images.setdefault(key, [])  # Retain source images that have no targets.
        if "boxes" in row:
            labels = row.get("labels", [0] * len(row["boxes"]))
            for box, label in zip(row["boxes"], labels):
                x1, y1, x2, y2 = map(float, box)
                images[key].append({"bbox": [x1, y1, x2 - x1, y2 - y1], "label": label})
        else:
            if row.get("bbox_format", "xywh") != "xywh":
                raise ValueError("per-annotation bbox must use xywh")
            images[key].append({"bbox": list(map(float, row["bbox"])), "label": row.get("label", 0)})
    if not images:
        raise ValueError("empty detection manifest")
    return [
        {"image_path": image_path, "split": split, "annotations": annotations}
        for (image_path, split), annotations in images.items()
    ]


class DetectionData(Dataset):
    def __init__(self, rows: list[dict], root: Path, split: str, size: int, stride: int) -> None:
        grouped = defaultdict(list)
        for row in rows:
            if row["split"] == split:
                grouped[row["image_path"]].extend(row["annotations"])
        self.root = root
        self.size = size
        self.sources = dict(grouped)
        self.samples = []
        self.source_boxes = {}
        self.source_sizes = {}
        self._cached_path = None
        self._cached_rgb = None
        self.decode_count = 0
        for path, boxes in sorted(grouped.items()):
            with Image.open(self.resolve(path)) as image:
                width, height = image.size
            self.source_sizes[path] = (height, width)
            self.source_boxes[path] = torch.tensor(
                [
                    [
                        max(0, row["bbox"][0]),
                        max(0, row["bbox"][1]),
                        min(width, row["bbox"][0] + row["bbox"][2]),
                        min(height, row["bbox"][1] + row["bbox"][3]),
                    ]
                    for row in boxes
                ],
                dtype=torch.float32,
            ).reshape(-1, 4)
            for top in tile_starts(height, size, stride):
                for left in tile_starts(width, size, stride):
                    kept = []
                    for row in boxes:
                        x, y, width_box, height_box = row["bbox"]
                        intersection_width = max(0, min(x + width_box, left + size) - max(x, left))
                        intersection_height = max(0, min(y + height_box, top + size) - max(y, top))
                        if intersection_width * intersection_height >= 0.5 * width_box * height_box:
                            kept.append(row)
                    self.samples.append((path, kept, left, top))

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def __len__(self) -> int:
        return len(self.samples)

    def image(self, relative: str) -> np.ndarray:
        # Evaluation traverses adjacent tiles in source order, so caching one decoded
        # source image removes the repeated PNG decode that dominated HMCHH runtime.
        if relative != self._cached_path:
            with Image.open(self.resolve(relative)) as source:
                self._cached_rgb = np.asarray(source.convert("RGB")).copy()
            self._cached_path = relative
            self.decode_count += 1
        assert self._cached_rgb is not None
        return self._cached_rgb

    def __getitem__(self, index: int):
        relative, rows, left, top = self.samples[index]
        source = self.image(relative)
        height, width = source.shape[:2]
        raw = source[top : min(top + self.size, height), left : min(left + self.size, width)]
        array = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        array[: raw.shape[0], : raw.shape[1]] = raw
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255
        tensor = (tensor - tensor.new_tensor(MEAN)[:, None, None]) / tensor.new_tensor(STD)[:, None, None]
        boxes = []
        for row in rows:
            x, y, width_box, height_box = row["bbox"]
            x1, y1 = max(0, x - left), max(0, y - top)
            x2, y2 = min(self.size, x + width_box - left), min(self.size, y + height_box - top)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
        return tensor, {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "relative_path": relative,
            "source_boxes": self.source_boxes[relative],
            "source_size": self.source_sizes[relative],
            "origin": (left, top),
        }


def collate(batch):
    return torch.stack([item[0] for item in batch]), [item[1] for item in batch]


def tokens(backbone, images):
    with torch.no_grad():
        output = backbone.get_intermediate_layers(images, n=1)[0]
    return (output[0] if isinstance(output, tuple) else output).clone()


def balance(data: DetectionData, seed: int):
    positive = [index for index, sample in enumerate(data.samples) if sample[1]]
    empty = [index for index, sample in enumerate(data.samples) if not sample[1]]
    random.Random(seed).shuffle(empty)
    selected = sorted(positive + empty[: len(positive)])
    return Subset(data, selected), {
        "positive": len(positive),
        "empty_before": len(empty),
        "empty_after": min(len(empty), len(positive)),
    }


def aggregate(predictions: list[dict], targets: list[dict], threshold: float, maximum: int):
    grouped = defaultdict(lambda: {"boxes": [], "scores": []})
    truth = {}
    for prediction, target in zip(predictions, targets):
        boxes = prediction["boxes"].numpy().copy()
        left, top = target["origin"]
        height, width = target["source_size"]
        boxes[:, 0::2] = np.clip(boxes[:, 0::2] + left, 0, width)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2] + top, 0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        grouped[target["relative_path"]]["boxes"].append(boxes[valid])
        grouped[target["relative_path"]]["scores"].append(prediction["scores"].numpy()[valid])
        truth.setdefault(
            target["relative_path"],
            {
                "boxes": target["source_boxes"],
                "labels": torch.zeros(len(target["source_boxes"]), dtype=torch.long),
            },
        )
    final = []
    for path in sorted(truth):
        boxes = np.concatenate(grouped[path]["boxes"])
        scores = np.concatenate(grouped[path]["scores"])
        keep = nms(boxes, scores, threshold)[:maximum]
        final.append(
            {
                "boxes": torch.from_numpy(boxes[keep]),
                "scores": torch.from_numpy(scores[keep]),
                "labels": torch.zeros(len(keep), dtype=torch.long),
            }
        )
    return final, [truth[path] for path in sorted(truth)]


@torch.no_grad()
def evaluate(backbone, head, loader, device, args, score_threshold: float):
    """Evaluate one split after filtering tile candidates at ``score_threshold``."""
    head.eval()
    predictions = []
    targets = []
    started = time.monotonic()
    for step, (images, batch_targets) in enumerate(loader, 1):
        predictions.extend(
            decode(head(tokens(backbone, images.to(device))), args.image_size, args.topk, score_threshold)
        )
        targets.extend(batch_targets)
        if args.log_every and step % args.log_every == 0:
            print(
                {
                    "phase": "evaluate",
                    "batches": step,
                    "total_batches": len(loader),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                },
                flush=True,
            )
    predictions, targets = aggregate(predictions, targets, args.nms_threshold, args.max_detections)
    return detection_map(predictions, targets) | point_metrics(predictions, targets, args.point_radius)


def resolve_score_thresholds(
    legacy: float | None,
    selection: float | None,
    test: float | None,
) -> tuple[float, float]:
    """Resolve stage-specific thresholds while preserving the old CLI option."""
    if legacy is not None and (selection is not None or test is not None):
        raise ValueError(
            "--score-threshold cannot be combined with --selection-score-threshold or --test-score-threshold"
        )
    if legacy is not None:
        return legacy, legacy
    return (
        DEFAULT_SELECTION_SCORE_THRESHOLD if selection is None else selection,
        DEFAULT_TEST_SCORE_THRESHOLD if test is None else test,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/CELIA_visual.pth")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--tile-stride", type=int, default=288)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--workers", type=int, default=0,
        help="DataLoader workers; 0 is the safe default for large HMCHH source images.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument(
        "--score-threshold", type=float,
        help="Legacy compatibility option: use one confidence threshold for validation and test.",
    )
    parser.add_argument(
        "--selection-score-threshold", type=float,
        help=f"Validation Point-F1 checkpoint-selection threshold (default: {DEFAULT_SELECTION_SCORE_THRESHOLD}).",
    )
    parser.add_argument(
        "--test-score-threshold", type=float,
        help=f"Final test prediction/AP threshold (default: {DEFAULT_TEST_SCORE_THRESHOLD}).",
    )
    parser.add_argument("--score-thresholds", type=float, nargs="+", help="Threshold sweep used only with --eval-only.")
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--point-radius", type=float, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--head-weights", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    try:
        args.selection_score_threshold, args.test_score_threshold = resolve_score_thresholds(
            args.score_threshold, args.selection_score_threshold, args.test_score_threshold
        )
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = parse_args()
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_manifest(args.manifest)
    if args.limit_per_split:
        selected = []
        for split in ("train", "val", "test"):
            paths = sorted({row["image_path"] for row in rows if row["split"] == split})[: args.limit_per_split]
            selected.extend(row for row in rows if row["split"] == split and row["image_path"] in paths)
        rows = selected

    datasets = {
        split: DetectionData(rows, args.image_root, split, args.image_size, args.tile_stride)
        for split in ("train", "val", "test")
    }
    if not all(map(len, datasets.values())):
        raise ValueError("manifest must contain non-empty train, val, and test splits")
    train, balance_report = balance(datasets["train"], args.seed)

    def make_train():
        return DataLoader(
            train, args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate,
            generator=torch.Generator().manual_seed(args.seed),
        )

    val_loader = DataLoader(datasets["val"], args.batch_size, num_workers=args.workers, collate_fn=collate)
    test_loader = DataLoader(datasets["test"], args.batch_size, num_workers=args.workers, collate_fn=collate)
    print(
        {
            "tiles": {split: len(data) for split, data in datasets.items()},
            "train_balance": balance_report,
            "workers": args.workers,
            "source_image_cache": True,
            "training_shuffle": "seeded_random",
            "selection_score_threshold": args.selection_score_threshold,
            "test_score_threshold": args.test_score_threshold,
        },
        flush=True,
    )

    device = torch.device(args.device)
    backbone = load_backbone(args.weights).to(device).eval()
    torch.manual_seed(args.seed)
    head = FCOSLiteHead(backbone.embed_dim).to(device)
    if args.head_weights:
        payload = torch.load(args.head_weights, map_location="cpu")
        head.load_state_dict(payload.get("head", payload))

    if args.eval_only:
        if not args.head_weights:
            raise ValueError("--eval-only requires --head-weights")
        loader = val_loader if args.eval_split == "val" else test_loader
        default_threshold = args.selection_score_threshold if args.eval_split == "val" else args.test_score_threshold
        sweep = []
        for threshold in args.score_thresholds or [default_threshold]:
            metrics = evaluate(backbone, head, loader, device, args, threshold)
            sweep.append({"score_threshold": threshold, **metrics})
            print(sweep[-1], flush=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = {"model": "CELIA", "split": args.eval_split, "head_weights": str(args.head_weights), "results": sweep}
        (args.output_dir / "threshold_sweep_results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    best, best_loss, best_state, best_epoch, history = -1.0, float("inf"), None, None, []
    for epoch in range(args.epochs):
        head.train()
        running = 0.0
        train_loader = make_train()
        started = time.monotonic()
        for step, (images, targets_) in enumerate(train_loader, 1):
            xywh = []
            for target in targets_:
                box = target["boxes"].to(device)
                xywh.append(torch.stack((box[:, 0], box[:, 1], box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]), 1))
            optimizer.zero_grad(set_to_none=True)
            loss = dense_loss(head(tokens(backbone, images.to(device))), xywh, args.image_size)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu())
            if args.log_every and step % args.log_every == 0:
                print(
                    {"phase": "train", "epoch": epoch + 1, "batches": step, "total_batches": len(train_loader),
                     "elapsed_seconds": round(time.monotonic() - started, 1)},
                    flush=True,
                )
        epoch_loss = running / max(1, len(train_loader))
        validation = evaluate(backbone, head, val_loader, device, args, args.selection_score_threshold)
        history.append(
            {"epoch": epoch + 1, "loss": epoch_loss, "score_threshold": args.selection_score_threshold, "val": validation}
        )
        print(history[-1], flush=True)
        if validation["point_f1"] > best or (validation["point_f1"] == best and epoch_loss < best_loss):
            best, best_loss, best_epoch = validation["point_f1"], epoch_loss, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"head": best_state, "protocol": "FCOS-Lite", "best_epoch": best_epoch,
         "selection_score_threshold": args.selection_score_threshold},
        args.output_dir / "best_head.pth",
    )
    test_metrics = evaluate(backbone, head, test_loader, device, args, args.test_score_threshold)
    result = {
        "model": "CELIA",
        "protocol": {
            "head": "FCOS-Lite", "backbone": "frozen", "class_agnostic": True,
            "image_size": args.image_size, "tile_stride": args.tile_stride,
            "edge_tiling": "fixed_stride_black_pad", "box_coordinates": "grid_center_ltrb",
            "ap_matching": "best_unmatched_eligible", "min_visible_fraction": 0.5,
            "selection_metric": "validation point_f1_then_training_loss",
            "selection_score_threshold": args.selection_score_threshold,
            "test_score_threshold": args.test_score_threshold,
            "ap_score_filter": args.test_score_threshold,
            "nms_threshold": args.nms_threshold, "topk_per_tile": args.topk,
            "max_detections_per_source": args.max_detections, "point_radius": args.point_radius,
            "train_balance": balance_report, "source_image_cache": True,
            "training_shuffle": "seeded_random",
        },
        "best_epoch": best_epoch,
        "history": history,
        "test": {"score_threshold": args.test_score_threshold, **test_metrics},
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
