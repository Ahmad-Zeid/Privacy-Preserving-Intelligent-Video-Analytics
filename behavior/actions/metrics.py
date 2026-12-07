"""Classification metrics in numpy (no sklearn): macro-F1, per-class accuracy, confusion matrix,
and the per-group breakdown used by the person-size ablation."""

from __future__ import annotations

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Rows = true, cols = predicted. A prediction of -1 (abstain) has no column: it still counts
    in its true class's support (`support`), so it lowers recall without adding a false positive."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    m = y_pred >= 0
    np.add.at(cm, (y_true[m], y_pred[m]), 1)
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Unweighted mean F1 over every class that occurs in y_true OR y_pred (scikit-learn's default
    label set), so predictions into a class absent from y_true still cost F1."""
    cm = confusion(y_true, y_pred, num_classes)
    n = np.bincount(np.asarray(y_true, dtype=int), minlength=num_classes)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    used = (n > 0) | (cm.sum(0) > 0)
    return float(f1[used].mean()) if used.any() else 0.0


def per_class_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, float | None]:
    """Recall per class (fraction of that class's samples predicted right); None if no support."""
    cm = confusion(y_true, y_pred, len(classes))
    n = np.bincount(np.asarray(y_true, dtype=int), minlength=len(classes))
    return {c: (float(cm[i, i] / n[i]) if n[i] else None) for i, c in enumerate(classes)}


def support(y_true: np.ndarray, classes: list[str]) -> dict[str, int]:
    counts = np.bincount(np.asarray(y_true, dtype=int), minlength=len(classes))
    return {c: int(counts[i]) for i, c in enumerate(classes)}


def by_group(
    y_true: np.ndarray, y_pred: np.ndarray, groups: list[str], classes: list[str], min_n: int = 20
) -> dict[str, dict]:
    """Per group (person-size bin): n, accuracy, class support (so a gap can be checked against the
    class mix) and macro-F1 when the group has at least `min_n` samples (else None)."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[g] = {
            "n": int(m.sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()),
            "macro_f1": macro_f1(y_true[m], y_pred[m], len(classes)) if m.sum() >= min_n else None,
            "class_support": support(y_true[m], classes),
        }
    return out


def count_only_baseline(train_counts, train_labels, val_counts, val_labels) -> float:
    """Val macro-F1 of a classifier that sees ONLY a per-window count (e.g. posed grid points).
    Each count value predicts the most frequent train label with that count; counts unseen in
    train predict the overall most frequent train label. A high value means the count alone (here:
    how long MEVA boxes the person, i.e. the activity's duration) separates the classes."""
    from collections import Counter

    classes = sorted(set(train_labels) | set(val_labels))
    idx = {c: i for i, c in enumerate(classes)}
    by_count: dict = {}
    for n, y in zip(train_counts, train_labels, strict=True):
        by_count.setdefault(int(n), Counter())[y] += 1
    overall = Counter(train_labels).most_common(1)[0][0]
    rule = {n: c.most_common(1)[0][0] for n, c in by_count.items()}
    pred = [idx[rule.get(int(n), overall)] for n in val_counts]
    return macro_f1(np.array([idx[y] for y in val_labels]), np.array(pred), len(classes))
