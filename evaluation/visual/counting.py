#!/usr/bin/env python3
"""Dataset-local class-specific cell counting from frozen CLS features."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler


ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def nanmean_or_none(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=float)
    return None if np.isnan(array).all() else float(np.nanmean(array))


def count_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    absolute_error = np.abs(y_true - y_pred)
    rounded_error = np.abs(y_true - np.rint(y_pred))
    positive = y_true > 0
    zero = ~positive
    predicted_positive = y_pred >= 0.5
    true_positive = int(np.sum(positive & predicted_positive))
    return {
        "n_test": int(len(y_true)),
        "n_positive": int(positive.sum()),
        "n_zero": int(zero.sum()),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "nmae": float(mean_absolute_error(y_true, y_pred) / max(float(np.mean(y_true)), 1e-12)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "positive_mae": float(absolute_error[positive].mean()) if positive.any() else float("nan"),
        "zero_mae": float(absolute_error[zero].mean()) if zero.any() else float("nan"),
        "presence_precision": true_positive / max(int(predicted_positive.sum()), 1),
        "presence_recall": true_positive / max(int(positive.sum()), 1),
        "within_1": float(np.mean(rounded_error <= 1)),
        "within_3": float(np.mean(rounded_error <= 3)),
        "pearson_r": float(pearsonr(y_true, y_pred).statistic) if np.std(y_pred) > 0 else 0.0,
        "spearman_rho": float(spearmanr(y_true, y_pred).statistic) if np.std(y_pred) > 0 else 0.0,
        "mean_true_count": float(np.mean(y_true)),
        "mean_predicted_count": float(np.mean(y_pred)),
    }


def transform_features(train_x: np.ndarray, eval_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    eval_scaled = scaler.transform(eval_x)
    components = min(256, train_scaled.shape[1], len(train_scaled) - 1)
    if components < 1:
        raise ValueError("counting requires at least two training samples")
    pca = PCA(n_components=components, random_state=42)
    return pca.fit_transform(train_scaled), pca.transform(eval_scaled)


def predict(train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, alpha: float) -> np.ndarray:
    model = Ridge(alpha=alpha)
    model.fit(train_x, np.log1p(train_y))
    return np.maximum(0.0, np.expm1(model.predict(eval_x)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--exclude-datasets", nargs="*", default=[])
    args = parser.parse_args()

    manifest = list(csv.DictReader(args.manifest.open(encoding="utf-8-sig")))
    required = {"sample_id", "dataset_name", "image_path", "split", "counts_by_class"}
    if not manifest or not required <= set(manifest[0]):
        parser.error(f"manifest requires columns: {sorted(required)}")
    excluded = set(args.exclude_datasets)
    manifest = [row for row in manifest if row["dataset_name"] not in excluded]
    targets = {row["sample_id"]: json.loads(row["counts_by_class"]) for row in manifest}

    with np.load(args.features, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    aligned = {"X", "splits", "dataset_names", "sample_ids"}
    if not aligned <= set(arrays):
        raise ValueError(f"feature archive requires arrays: {sorted(aligned)}")
    keep = np.asarray([dataset not in excluded for dataset in arrays["dataset_names"]], dtype=bool)
    arrays = {
        key: value[keep] if value.ndim > 0 and value.shape[0] == len(keep) else value
        for key, value in arrays.items()
    }
    feature_ids = set(arrays["sample_ids"].tolist())
    if feature_ids != set(targets):
        by_path = {row["image_path"]: json.loads(row["counts_by_class"]) for row in manifest}
        if feature_ids == set(by_path):
            targets = by_path
        else:
            raise RuntimeError("feature cache and counting manifest sample IDs differ")

    per_class: list[dict] = []
    predictions: list[dict] = []
    reconstructed_totals: list[dict] = []
    for dataset in sorted(set(arrays["dataset_names"].tolist())):
        selected = arrays["dataset_names"] == dataset
        x = arrays["X"][selected].astype(np.float64, copy=False)
        splits = arrays["splits"][selected]
        sample_ids = arrays["sample_ids"][selected]
        classes = sorted({label for sample_id in sample_ids for label in targets[sample_id]})
        train, val, test = splits == "train", splits == "val", splits == "test"
        if not train.any() or not val.any() or not test.any():
            raise ValueError(f"{dataset}: train, val, and test must all be non-empty")
        train_x, val_x = transform_features(x[train], x[val])
        train_val_x, test_x = transform_features(x[train | val], x[test])
        dataset_predictions = np.zeros((int(test.sum()), len(classes)), dtype=np.float64)
        dataset_truth = np.zeros_like(dataset_predictions)
        for class_index, class_name in enumerate(classes):
            y = np.asarray([targets[sample_id].get(class_name, 0) for sample_id in sample_ids], dtype=np.float64)
            validation = []
            for alpha in ALPHAS:
                val_prediction = predict(train_x, y[train], val_x, alpha)
                validation.append((float(mean_absolute_error(y[val], val_prediction)), alpha))
            validation_mae, best_alpha = min(validation)
            test_prediction = predict(train_val_x, y[train | val], test_x, best_alpha)
            dataset_predictions[:, class_index] = test_prediction
            dataset_truth[:, class_index] = y[test]
            per_class.append({
                "model": args.model_name,
                "dataset": dataset,
                "class_name": class_name,
                "selected_alpha": best_alpha,
                "validation_mae": validation_mae,
                **count_metrics(y[test], test_prediction),
            })
            for sample_id, truth, estimate in zip(sample_ids[test], y[test], test_prediction):
                predictions.append({
                    "sample_id": sample_id,
                    "dataset": dataset,
                    "class_name": class_name,
                    "true_count": int(truth),
                    "predicted_count": float(estimate),
                })
        reconstructed_totals.append({
            "model": args.model_name,
            "dataset": dataset,
            **count_metrics(dataset_truth.sum(axis=1), dataset_predictions.sum(axis=1)),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in (
        ("per_class_results.csv", per_class),
        ("test_predictions_by_class.csv", predictions),
        ("reconstructed_total_results.csv", reconstructed_totals),
    ):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    macro_keys = (
        "mae", "nmae", "rmse", "positive_mae", "zero_mae", "presence_precision",
        "presence_recall", "within_1", "within_3", "pearson_r", "spearman_rho",
    )
    summary = {
        "model": args.model_name,
        "protocol": "dataset-local per-class frozen CLS; log1p Ridge; validation-selected alpha; refit train+val",
        "excluded_datasets": sorted(excluded),
        "n_datasets": len(reconstructed_totals),
        "n_dataset_local_classes": len(per_class),
        "class_macro_average": {
            key: nanmean_or_none([float(row[key]) for row in per_class]) for key in macro_keys
        },
        "reconstructed_total_macro_average": {
            key: nanmean_or_none([float(row[key]) for row in reconstructed_totals]) for key in macro_keys
        },
        "limitations": [
            "Classes are dataset-local and are not merged across incompatible ontologies.",
            "Targets are retained annotation counts rather than independently adjudicated biological totals.",
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
