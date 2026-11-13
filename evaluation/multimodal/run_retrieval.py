#!/usr/bin/env python3
"""Evaluate CELIA on the source-annotated bidirectional retrieval benchmark."""
from __future__ import annotations

import argparse
import hashlib
from filelock import FileLock
from importlib.metadata import version
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
from cyto_runtime import build_multimodal_preprocess, load_alignment_model  # noqa: E402

from cyto_runtime.loaders import resolve_device

EXPERIMENTS = ("full_caption", "attribute_query")
TEXT_FIELDS = {"primary": "caption_concept_morphology", "within": "caption_morphology_only"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def validate_benchmark(data_root: Path) -> None:
    required = [
        data_root / "images.jsonl",
        data_root / "scripts" / "make_similarity.py",
        data_root / "scripts" / "evaluate_retrieval.py",
    ]
    for experiment in EXPERIMENTS:
        required.extend(
            [
                data_root / "experiments" / experiment / "texts.jsonl",
                data_root / "experiments" / experiment / "qrels.npz",
            ]
        )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("retrieval benchmark is incomplete:\n" + "\n".join(missing))


@torch.inference_mode()
def encode_images(model, rows: list[dict], data_root: Path, device, batch_size: int) -> np.ndarray:
    transform = build_multimodal_preprocess()
    chunks = []
    for start in range(0, len(rows), batch_size):
        tensors = []
        for row in rows[start : start + batch_size]:
            path = data_root / row["roi_path"]
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
        features, _, _ = model.visual_model(torch.stack(tensors).to(device))
        chunks.append(F.normalize(features.float(), dim=-1).cpu().numpy())
        print(f"images {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(chunks)


@torch.inference_mode()
def encode_texts(model, tokenizer, texts: list[str], device, batch_size: int) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), batch_size):
        tokens = {
            key: value.to(device)
            for key, value in tokenizer.tokenize(texts[start : start + batch_size]).items()
        }
        features = model.text_model(tokens, head="robust")
        chunks.append(F.normalize(features.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def save_embeddings(path: Path, ids: list[str], embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, ids=np.asarray(ids), embeddings=embeddings.astype(np.float32))


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_signature(root, data_root, image_rows, device):
    paths = [
        root / "weights/CELIA_visual.pth", root / "weights/CELIA_alignment.pth",
        Path(__file__), data_root / "images.jsonl",
        *(data_root / "experiments" / name / "texts.jsonl" for name in EXPERIMENTS),
        *sorted((root / "runtime").rglob("*.py")),
        *sorted(p for p in (root / "base_models/pubmedbert").rglob("*") if p.is_file()),
        *(data_root / row["roi_path"] for row in image_rows),
    ]
    digest = hashlib.sha256(str(device).encode())
    for package in ("torch", "torchvision", "transformers", "Pillow"):
        digest.update(f"{package}={version(package)};".encode())
    for path in paths:
        digest.update(file_digest(path).encode())
    return digest.hexdigest()


def run(command: list[str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=128)
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    validate_benchmark(data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".evaluation.lock")):
        evaluate(args, data_root)


def evaluate(args, data_root):
    feature_dir = args.output_dir / "features"
    image_rows = read_jsonl(data_root / "images.jsonl")
    text_rows = {
        experiment: read_jsonl(data_root / "experiments" / experiment / "texts.jsonl")
        for experiment in EXPERIMENTS
    }
    expected = [feature_dir / "images.npz"] + [
        feature_dir / f"{experiment}_{track}.npz"
        for experiment in EXPERIMENTS
        for track in TEXT_FIELDS
    ]
    signature = feature_signature(ROOT, data_root, image_rows, resolve_device(args.device))
    stamp = feature_dir / "feature_signature.json"
    reusable = False
    if args.reuse_features and stamp.is_file() and all(path.is_file() for path in expected):
        try:
            reusable = json.loads(stamp.read_text(encoding="utf-8")) == {
                "inputs": signature, "outputs": [file_digest(path) for path in expected],
            }
        except (ValueError, OSError):
            pass
    if not reusable:
        stamp.unlink(missing_ok=True)
        model, tokenizer = load_alignment_model(ROOT, args.device)
        device = next(model.parameters()).device
        model.eval()
        print(f"device={device}", flush=True)
        save_embeddings(
            feature_dir / "images.npz",
            [row["image_id"] for row in image_rows],
            encode_images(model, image_rows, data_root, device, args.image_batch_size),
        )
        for experiment, rows in text_rows.items():
            ids = [row["text_id"] for row in rows]
            for track, field in TEXT_FIELDS.items():
                missing = [row["text_id"] for row in rows if not str(row.get(field, "")).strip()]
                if missing:
                    raise ValueError(f"{experiment}/{field} is empty for {len(missing)} texts")
                embeddings = encode_texts(
                    model, tokenizer, [row[field] for row in rows], device, args.text_batch_size
                )
                save_embeddings(feature_dir / f"{experiment}_{track}.npz", ids, embeddings)
                print(f"texts {experiment}/{track}: {len(rows)}", flush=True)

        stamp.write_text(json.dumps({"inputs": signature, "outputs": [file_digest(path) for path in expected]}), encoding="utf-8")

    for experiment in EXPERIMENTS:
        scores = args.output_dir / f"{experiment}_scores.npz"
        metrics = args.output_dir / f"{experiment}_metrics.json"
        run(
            [
                sys.executable,
                str(data_root / "scripts" / "make_similarity.py"),
                "--data-root", str(data_root),
                "--experiment", experiment,
                "--image-embeddings", str(feature_dir / "images.npz"),
                "--text-primary", str(feature_dir / f"{experiment}_primary.npz"),
                "--text-within", str(feature_dir / f"{experiment}_within.npz"),
                "--out", str(scores),
            ]
        )
        run(
            [
                sys.executable,
                str(data_root / "scripts" / "evaluate_retrieval.py"),
                "--data-root", str(data_root),
                "--experiment", experiment,
                "--scores", str(scores),
                "--out", str(metrics),
            ]
        )

    summary = {
        "model": "CELIA",
        "protocol": "source_annotated_bidirectional_retrieval_v1",
        "data_root": str(data_root),
        "n_images": len(image_rows),
        "experiments": {},
    }
    for experiment in EXPERIMENTS:
        payload = json.loads((args.output_dir / f"{experiment}_metrics.json").read_text(encoding="utf-8"))
        summary["experiments"][experiment] = {
            track: {
                direction: result["datasets"]
                for direction, result in track_payload.items()
            }
            for track, track_payload in payload["tracks"].items()
        }
    (args.output_dir / "CELIA_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"completed: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
