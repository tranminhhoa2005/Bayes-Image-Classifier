from __future__ import annotations

import numpy as np


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | np.ndarray,
) -> np.ndarray:
    """Build a confusion matrix without using an external ML metrics package."""
    label_list = [str(label) for label in labels]
    index = {label: position for position, label in enumerate(label_list)}
    matrix = np.zeros((len(label_list), len(label_list)), dtype=np.int64)

    for actual, predicted in zip(y_true, y_pred):
        actual_name = str(actual)
        predicted_name = str(predicted)
        if actual_name in index and predicted_name in index:
            matrix[index[actual_name], index[predicted_name]] += 1
    return matrix


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | np.ndarray,
) -> tuple[dict[str, float], dict[str, dict[str, float]], np.ndarray]:
    """Return accuracy, macro precision/recall, per-class metrics and matrix."""
    label_list = [str(label) for label in labels]
    matrix = confusion_matrix(y_true, y_pred, label_list)
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0

    per_class: dict[str, dict[str, float]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []

    for index, class_name in enumerate(label_list):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {"precision": precision, "recall": recall, "f1_score": f1_score}
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

    summary = {
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precisions)) if precisions else 0.0,
        "recall_macro": float(np.mean(recalls)) if recalls else 0.0,
        "f1_macro": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }
    return summary, per_class, matrix
