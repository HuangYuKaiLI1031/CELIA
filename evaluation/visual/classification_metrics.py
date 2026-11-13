"""Shared fixed-task classification metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, y_pred, probabilities, probability_classes, task_classes):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); probabilities = np.asarray(probabilities)
    task_classes = np.asarray(task_classes); probability_classes = np.asarray(probability_classes)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=task_classes, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, labels=task_classes, average="weighted", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=task_classes, average="macro", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, labels=task_classes, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=task_classes, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=task_classes, average="weighted", zero_division=0),
    }
    aucs = []
    for column, class_id in enumerate(probability_classes):
        binary = y_true == class_id
        if binary.any() and (~binary).any():
            aucs.append(roc_auc_score(binary, probabilities[:, column]))
    result["auc_ovr_macro"] = float(np.mean(aucs)) if aucs else None
    result["auc_evaluable_classes"] = len(aucs)
    return {key: None if value is None else float(value) for key, value in result.items()}
