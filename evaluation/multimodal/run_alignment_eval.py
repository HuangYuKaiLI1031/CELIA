#!/usr/bin/env python3
"""Run the released CELIA zero-shot evaluation protocol."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from dataset_zero_shot import dataset_candidate_metrics

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
from cyto_runtime import build_alignment_zero_shot_preprocess, load_alignment_model  # noqa: E402
from multimodal.evaluation import (  # noqa: E402
    class_level_retrieval_metrics,
    class_level_retrieval_metrics_by_concept_groups,
    group_by_dataset_metrics,
)


def read_rows(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in rows
        if row.get("concept_id")
        and str(row.get("image_exists", "1")).strip().casefold() not in {"0", "false", "no"}
    ]
    rows = rows if limit is None else rows[:limit]
    if not rows or "concept_id" not in rows[0]:
        raise ValueError("manifest must contain concept_id and at least one row")
    return rows


def read_concept_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "concept_id" not in rows[0]:
        raise ValueError("concept table must contain concept_id and at least one row")
    return rows


def resolve_image(row: dict[str, str], root: Path | None) -> Path:
    value = row.get("resolved_image_path") or row.get("image_path")
    if not value:
        raise ValueError("manifest row has no resolved_image_path or image_path")
    path = Path(value)
    return path if path.is_absolute() or root is None else root / path


@torch.inference_mode()
def encode_images(model, rows, transform, device, image_root, batch_size):
    chunks = []
    for start in range(0, len(rows), batch_size):
        batch = []
        for row in rows[start : start + batch_size]:
            with Image.open(resolve_image(row, image_root)) as handle:
                batch.append(transform(handle.convert("RGB")))
        features, _, _ = model.visual_model(torch.stack(batch).to(device))
        chunks.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def encode_texts(model, tokenizer, texts, device, batch_size=64):
    chunks = []
    for start in range(0, len(texts), batch_size):
        tokens = {key: value.to(device) for key, value in tokenizer.tokenize(texts[start : start + batch_size]).items()}
        chunks.append(F.normalize(model.text_model(tokens, head="robust").float(), dim=-1).cpu())
    return torch.cat(chunks)


def rank_metrics(similarity: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    ranks = (similarity.argsort(1, descending=True) == labels[:, None]).nonzero()[:, 1] + 1
    return {f"r@{k}": float((ranks <= k).float().mean()) for k in (1, 5, 10)} | {
        "mrr": float((1.0 / ranks.float()).mean())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--concepts",
        type=Path,
        help="optional independent concept/text bank; defaults to texts in the image manifest",
    )
    parser.add_argument("--concept-groups", type=Path, help="JSON mapping group names to lists of canonical concept IDs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--text-field", default="caption_diagnostic")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    rows = read_rows(args.manifest, args.max_rows)
    model, tokenizer = load_alignment_model(ROOT, args.device)
    device = next(model.parameters()).device
    images = encode_images(
        model,
        rows,
        build_alignment_zero_shot_preprocess(),
        device,
        args.image_root,
        args.batch_size,
    )
    concept_rows = read_concept_rows(args.concepts) if args.concepts else rows
    buckets: dict[str, set[str]] = defaultdict(set)
    for row in concept_rows:
        text = (row.get(args.text_field) or row.get("canonical_label") or "").strip()
        if not text:
            raise ValueError(f"empty text for concept {row['concept_id']}")
        buckets[row["concept_id"]].add(text)
    concepts = sorted(buckets)
    missing_concepts = sorted({row["concept_id"] for row in rows} - set(concepts))
    if missing_concepts:
        raise ValueError(f"concept table is missing {len(missing_concepts)} targets: {missing_concepts}")
    prototypes = []
    for concept in concepts:
        encoded = encode_texts(model, tokenizer, sorted(buckets[concept]), device)
        prototypes.append(F.normalize(encoded.mean(0), dim=0))
    texts = torch.stack(prototypes)
    index = {concept: i for i, concept in enumerate(concepts)}
    labels = torch.tensor([index[row["concept_id"]] for row in rows])
    similarity = images @ texts.T

    dataset_names = []
    for row in rows:
        dataset = (row.get("dataset_name") or row.get("source_dataset") or "").strip()
        if not dataset:
            raise ValueError("manifest must contain dataset_name (or source_dataset)")
        dataset_names.append(dataset)
    metrics = class_level_retrieval_metrics(images, texts, labels, include_per_class=True)
    groups = json.loads(args.concept_groups.read_text(encoding="utf-8-sig")) if args.concept_groups else None
    if groups is None:
        published = json.loads(Path(__file__).with_name("alignment_concept_groups.json").read_text(encoding="utf-8"))
        if set(concepts) == {member for members in published.values() for member in members} and len(labels.unique()) == len(concepts):
            groups = published
    restricted = dataset_candidate_metrics(similarity.numpy(), labels.numpy(), dataset_names, concepts, groups)
    zero_shot = {
        "model": "CELIA",
        "protocol": "class_mean_text_retrieval_v1",
        "primary_key": "dataset_restricted_classification.overall.macro_f1",
        "ranking_candidate_space": "all supplied concept prototypes",
        "n_images": len(rows),
        "n_concepts": len(concepts),
        "n_datasets": len(set(dataset_names)),
        "text_stats": {
            "total_unique_texts": sum(len(texts) for texts in buckets.values()),
            "mean_n_texts": sum(len(texts) for texts in buckets.values()) / len(buckets),
            "min_n_texts": min(len(texts) for texts in buckets.values()),
            "max_n_texts": max(len(texts) for texts in buckets.values()),
        },
        "metrics": metrics,  # Global prototype-bank metrics retained for existing readers.
        "dataset_restricted_classification": restricted,
        "by_dataset_all_bank_candidates": group_by_dataset_metrics(
            similarity, labels, dataset_names, ks=(1, 5, 10)
        ),
    }
    if groups:
        indices = {name: [index[c] for c in members] for name, members in groups.items()}
        zero_shot["by_concept_group_all_bank_candidates"] = class_level_retrieval_metrics_by_concept_groups(
            images, texts, labels, indices
        )
    if len(concepts) == 64:
        zero_shot["by_dataset_full_64_candidates"] = zero_shot["by_dataset_all_bank_candidates"]
    retrieval = {"model": "CELIA", **metrics}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "zero_shot.json").write_text(json.dumps(zero_shot, indent=2) + "\n")
    (args.output_dir / "retrieval.json").write_text(json.dumps(retrieval, indent=2) + "\n")
    with (args.output_dir / "similarities.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["image_path", "target_concept_id", *concepts]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, scores in zip(rows, similarity):
            output = {
                "image_path": str(resolve_image(row, args.image_root)),
                "target_concept_id": row["concept_id"],
            }
            output.update({concept: float(score) for concept, score in zip(concepts, scores)})
            writer.writerow(output)
    print(json.dumps({"zero_shot": zero_shot, "retrieval": retrieval}, indent=2))


if __name__ == "__main__":
    main()
