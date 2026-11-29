"""Classification metrics in numpy (no sklearn): macro-F1, per-class accuracy, confusion matrix."""

from __future__ import annotations

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm  # rows = true, cols = predicted


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Mean F1 over the classes that appear in y_true (absent classes would only add zeros)."""
    cm = confusion(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = cm.sum(1) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def per_class_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, float | None]:
    """Recall per class (fraction of that class's samples predicted right); None if absent."""
    cm = confusion(y_true, y_pred, len(classes))
    n = cm.sum(1)
    return {c: (float(cm[i, i] / n[i]) if n[i] else None) for i, c in enumerate(classes)}


def accuracy_by_group(y_true: np.ndarray, y_pred: np.ndarray, groups: list[str]) -> dict[str, dict]:
    """Accuracy and count per group label (used for the person-height ablation)."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    return {
        g: {
            "accuracy": float((y_true[groups == g] == y_pred[groups == g]).mean()),
            "n": int((groups == g).sum()),
        }
        for g in sorted(set(groups.tolist()))
    }
