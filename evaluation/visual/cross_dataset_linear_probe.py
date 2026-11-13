#!/usr/bin/env python3
"""Bidirectional cross-dataset linear probes from a frozen feature cache."""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

try:
    from .classification_metrics import classification_metrics
except ImportError:
    from classification_metrics import classification_metrics


LABEL_MAP = {
    "BMT": {"HSIL": "HSIL", "LSIL": "LSIL", "NIL": "NILM"},
    "Cervix93": {"HSIL": "HSIL", "LSIL": "LSIL", "Negative": "NILM"},
    "APCData cervical cytology cells": {
        "ASCH": "ASC-H", "ASCUS": "ASC-US", "HSIL": "HSIL", "LSIL": "LSIL",
    },
    "cric 2021": {
        "ASC-H": "ASC-H", "ASC-US": "ASC-US", "HSIL": "HSIL", "LSIL": "LSIL",
        "Negative for intraepithelial lesion": "NILM", "SCC": "SCC",
    },
}

PAIRS = (
    ("BMT", "Cervix93", ("HSIL", "LSIL", "NILM")),
    ("APCData cervical cytology cells", "cric 2021", ("ASC-H", "ASC-US", "HSIL", "LSIL")),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def mapped_labels(dataset: str, labels: np.ndarray) -> np.ndarray:
    mapping = LABEL_MAP[dataset]
    return np.asarray([mapping.get(str(label), "") for label in labels])


def evaluate_direction(z: dict, model: str, source: str, target: str, classes: tuple[str, ...], seed: int):
    source_mask = z["dataset_names"] == source
    target_mask = z["dataset_names"] == target
    source_labels = mapped_labels(source, z["y"][source_mask])
    target_labels = mapped_labels(target, z["y"][target_mask])
    train = (z["splits"][source_mask] == "train") & np.isin(source_labels, classes)
    test = np.isin(target_labels, classes)
    if set(source_labels[train]) != set(classes):
        raise ValueError(f"{source}: source train does not contain all shared classes")

    class_to_id = {label: index for index, label in enumerate(classes)}
    y_train = np.asarray([class_to_id[label] for label in source_labels[train]])
    y_test = np.asarray([class_to_id[label] for label in target_labels[test]])
    x_train = z["X"][source_mask][train].astype(np.float32, copy=False)
    x_test = z["X"][target_mask][test].astype(np.float32, copy=False)
    n_components = min(256, x_train.shape[1], x_train.shape[0] - 1)
    reducer = PCA(n_components=n_components, random_state=seed).fit(x_train)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier = LogisticRegression(C=1, max_iter=500, solver="lbfgs", random_state=seed)
        classifier.fit(reducer.transform(x_train), y_train)
    probability = classifier.predict_proba(reducer.transform(x_test))
    prediction = classifier.classes_[probability.argmax(1)]
    metrics = classification_metrics(y_test, prediction, probability, classifier.classes_, np.arange(len(classes)))
    excluded = int((~test).sum())
    result = {
        "model": model, "source_dataset": source, "target_dataset": target,
        "shared_classes": list(classes), "n_source_train": int(train.sum()),
        "n_target_total": int(target_mask.sum()), "n_target_test": int(test.sum()),
        "n_target_excluded": excluded, "pca_components": n_components,
        "solver": "lbfgs", "C": 1.0, "max_iter": 500,
        "converged": not any(issubclass(item.category, ConvergenceWarning) for item in caught),
        "lr_n_iter": classifier.n_iter_.tolist(), **metrics,
    }
    target_global_ids = np.flatnonzero(target_mask)[test]
    predictions = []
    for global_id, truth, pred, scores in zip(target_global_ids, y_test, prediction, probability):
        predictions.append({
            "model": model, "protocol": "cross_dataset_linear_probe", "source_dataset": source,
            "target_dataset": target, "sample_id": str(z["sample_ids"][global_id]),
            "image_path": str(z["image_paths"][global_id]), "true_label": classes[truth],
            "predicted_label": classes[pred], "correct": int(truth == pred),
            "probabilities_json": json.dumps(
                {classes[class_id]: float(scores[column])
                 for column, class_id in enumerate(classifier.classes_)}, ensure_ascii=False
            ),
        })
    return result, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as payload:
        z = {key: payload[key] for key in payload.files}
    results, predictions = [], []
    for left, right, classes in PAIRS:
        for source, target in ((left, right), (right, left)):
            result, rows = evaluate_direction(z, args.model, source, target, classes, args.seed)
            results.append(result); predictions.extend(rows)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "results.csv", results)
    write_csv(args.output_dir / "predictions.csv", predictions)
    protocol = {
        "name": "bidirectional_cross_dataset_linear_probe",
        "feature_entry": "frozen normalized CLS from the release classification cache",
        "source_fit_split": "train only", "target_evaluation_split": "all samples",
        "preprocessing": "source-train-only PCA<=256 then LogisticRegression(lbfgs,C=1,max_iter=500)",
        "pairs": [{"left": left, "right": right, "shared_classes": list(classes)}
                  for left, right, classes in PAIRS],
        "note": "CRIC NILM and SCC are excluded because APCData has no matching classes.",
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
