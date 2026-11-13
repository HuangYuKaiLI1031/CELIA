#!/usr/bin/env python3
"""Linear probing from a frozen feature cache, with sample-level predictions."""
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
from sklearn.preprocessing import LabelEncoder

try:
    from .classification_metrics import classification_metrics
except ImportError:
    from classification_metrics import classification_metrics


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as payload:
        z = {key: payload[key] for key in payload.files}
    results, predictions = [], []
    for dataset in sorted(set(z["dataset_names"].tolist())):
        selected = z["dataset_names"] == dataset; global_ids = np.flatnonzero(selected)
        x = z["X"][selected].astype(np.float32, copy=False)
        labels, splits = z["y"][selected], z["splits"][selected]
        encoder = LabelEncoder().fit(labels[splits == "train"])
        if not np.isin(labels, encoder.classes_).all():
            raise ValueError(f"{dataset}: labels outside train classes")
        y = encoder.transform(labels); train = splits == "train"
        n_components = min(256, x.shape[1], max(1, int(train.sum()) - 1))
        reducer = PCA(n_components=n_components, random_state=args.seed).fit(x[train])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier = LogisticRegression(C=1, max_iter=500, solver="lbfgs", random_state=args.seed)
            classifier.fit(reducer.transform(x[train]), y[train])
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        for split in ("val", "test"):
            keep = splits == split
            if not keep.any(): continue
            probability = classifier.predict_proba(reducer.transform(x[keep]))
            prediction = classifier.classes_[probability.argmax(1)]
            metrics = classification_metrics(
                y[keep], prediction, probability, classifier.classes_, np.arange(len(encoder.classes_))
            )
            results.append({
                "model": args.model, "dataset": dataset, "split": split, "n": int(keep.sum()),
                "n_classes": len(encoder.classes_), "pca_components": n_components,
                "solver": "lbfgs", "C": 1.0, "max_iter": 500, "converged": converged,
                "lr_n_iter": classifier.n_iter_.tolist(), **metrics,
            })
            local_ids = np.flatnonzero(keep)
            for local_id, pred, scores in zip(local_ids, prediction, probability):
                global_id = global_ids[local_id]
                predictions.append({
                    "model": args.model, "task": "classification", "protocol": "linear_probe",
                    "dataset": dataset, "sample_id": z["sample_ids"][global_id],
                    "image_path": z["image_paths"][global_id], "split": split,
                    "true_label": labels[local_id], "predicted_label": encoder.inverse_transform([pred])[0],
                    "true_class_id": int(y[local_id]), "predicted_class_id": int(pred),
                    "max_probability": float(scores[np.flatnonzero(classifier.classes_ == pred)[0]]),
                    "probabilities_json": json.dumps(
                        {str(encoder.classes_[class_id]): float(scores[column])
                         for column, class_id in enumerate(classifier.classes_)}, ensure_ascii=False
                    ), "correct": int(pred == y[local_id]),
                })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    write_csv(args.output_dir / "classification_linear_probe_results.csv", results)
    write_csv(args.predictions, predictions)


if __name__ == "__main__":
    main()
