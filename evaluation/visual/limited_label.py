#!/usr/bin/env python3
"""Class-stratified limited-label probes on frozen CELIA feature caches."""
from __future__ import annotations

import argparse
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


def stratified_subset(indices: np.ndarray, labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Sample ``fraction`` independently per class, without replacement."""
    rng = np.random.default_rng(seed)
    selected = []
    for class_id in np.unique(labels[indices]):
        candidates = indices[labels[indices] == class_id]
        count = min(len(candidates), max(1, round(len(candidates) * fraction)))
        selected.extend(rng.choice(candidates, count, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    if any(not 0 < fraction <= 1 for fraction in args.fractions):
        parser.error("fractions must be in (0, 1]")

    with np.load(args.features, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    required = {"X", "y", "splits", "dataset_names"}
    if not required <= set(arrays):
        raise ValueError(f"feature archive requires arrays: {sorted(required)}")

    runs = []
    for dataset in sorted(set(arrays["dataset_names"].tolist())):
        selected = arrays["dataset_names"] == dataset
        x = arrays["X"][selected].astype(np.float32, copy=False)
        labels, splits = arrays["y"][selected], arrays["splits"][selected]
        encoder = LabelEncoder().fit(labels[splits == "train"])
        if not np.isin(labels, encoder.classes_).all():
            raise ValueError(f"{dataset}: labels outside train classes")
        y = encoder.transform(labels)
        train, test = np.flatnonzero(splits == "train"), splits == "test"
        if not test.any():
            raise ValueError(f"{dataset}: test split is empty")
        for fraction in args.fractions:
            for seed in args.seeds:
                subset = stratified_subset(train, y, fraction, seed)
                components = min(256, x.shape[1], len(subset) - 1)
                if components < 1:
                    raise ValueError(f"{dataset}: fewer than two selected training samples")
                reducer = PCA(n_components=components, random_state=seed).fit(x[subset])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    classifier = LogisticRegression(
                        C=1.0, max_iter=500, solver="lbfgs", random_state=seed
                    ).fit(reducer.transform(x[subset]), y[subset])
                probability = classifier.predict_proba(reducer.transform(x[test]))
                runs.append({
                    "dataset": str(dataset),
                    "fraction": fraction,
                    "seed": seed,
                    "n_train": len(subset),
                    "n_test": int(test.sum()),
                    "pca_components": components,
                    "converged": not any(issubclass(item.category, ConvergenceWarning) for item in caught),
                    "task_classes": encoder.classes_.tolist(),
                    **classification_metrics(
                        y[test], probability.argmax(1), probability,
                        classifier.classes_, np.arange(len(encoder.classes_)),
                    ),
                })

    summary = []
    metric_names = (
        "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
        "macro_f1", "weighted_f1", "auc_ovr_macro",
    )
    for dataset, fraction in sorted({(row["dataset"], row["fraction"]) for row in runs}):
        group = [row for row in runs if row["dataset"] == dataset and row["fraction"] == fraction]
        record = {"dataset": dataset, "fraction": fraction, "n_seeds": len(group)}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in group if row[metric] is not None], dtype=float)
            record[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) else None
        summary.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs, "summary": summary}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
