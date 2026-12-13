"""How much a frame is worth labeling, one function per strategy (P2). Higher = pick first.

Detections per frame: {"boxes": [[x0, y0, x1, y1], ...], "scores": [...], "labels": [class names]}.
A frame missing from a predictions dict has no detections.

- random: a seeded random number per frame (the baseline every active-learning paper compares to).
- least_confident: per box u = min(p, 1 - p) on its top class score; the frame gets its worst box.
  Max over boxes: one of the aggregations in Brust et al., "Active Learning for Deep Object
  Detection", VISAPP 2019.
- disagreement: SAM 3 (teacher) vs RF-DETR (student), boxes matched one-to-one per class at IoU >=
  `iou` (Hungarian); score 1 - F1, and 0 when neither has a box. A committee-disagreement idea
  (query-by-committee, Seung et al. 1992) with a committee of two.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

import numpy as np

EMPTY: dict[str, list] = {"boxes": [], "scores": [], "labels": []}


def random_scores(frames: Iterable[str], seed: int | str) -> dict[str, float]:
    """A random number per frame; the same seed gives the same numbers, whatever the list order."""
    rng = random.Random(seed)
    return {f: rng.random() for f in sorted(frames)}


def least_confident(
    preds: dict[str, dict[str, list]], frames: Iterable[str], min_score: float
) -> dict[str, float]:
    """max over the frame's boxes (score >= min_score) of min(p, 1 - p); 0 without boxes."""
    out = {}
    for f in frames:
        p = np.asarray(preds.get(f, EMPTY)["scores"], float)
        p = p[p >= min_score]
        out[f] = float(np.minimum(p, 1 - p).max()) if len(p) else 0.0
    return out


def box_iou(a: Any, b: Any) -> np.ndarray:
    """IoU of every box in a with every box in b (x0, y0, x1, y1): shape [len(a), len(b)]."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def matches(teacher_boxes: Any, student_boxes: Any, iou: float) -> int:
    """How many one-to-one pairs with IoU >= iou: as many pairs as possible, then the best IoU."""
    from scipy.optimize import linear_sum_assignment

    overlap = box_iou(teacher_boxes, student_boxes)
    if not overlap.size:
        return 0
    ok = overlap >= iou
    # Each pair is worth more than all IoUs together, so the number of pairs comes first.
    weight = np.where(ok, overlap.size + 1 + overlap, 0.0)
    rows, cols = linear_sum_assignment(weight, maximize=True)
    return int(ok[rows, cols].sum())


def frame_disagreement(teacher: dict[str, list], student: dict[str, list], iou: float) -> float:
    """1 - F1 of the student against the teacher, boxes matched per class; 0 if both are empty."""
    n_teacher, n_student = len(teacher["boxes"]), len(student["boxes"])
    if n_teacher == n_student == 0:
        return 0.0
    hits = 0
    for name in set(teacher["labels"]) & set(student["labels"]):
        t = [b for b, lab in zip(teacher["boxes"], teacher["labels"], strict=True) if lab == name]
        s = [b for b, lab in zip(student["boxes"], student["labels"], strict=True) if lab == name]
        hits += matches(t, s, iou)
    return 1 - 2 * hits / (n_teacher + n_student)  # F1 = 2 TP / (2 TP + FP + FN)


def keep_sure(dets: dict[str, list], thresholds: dict[str, float]) -> dict[str, list]:
    """Only the boxes with score >= their class's threshold."""
    if unknown := sorted(set(dets["labels"]) - set(thresholds)):
        raise ValueError(f"no threshold for classes {unknown}")
    pairs = enumerate(zip(dets["scores"], dets["labels"], strict=True))
    keep = [i for i, (score, name) in pairs if score >= thresholds[name]]
    return {k: [dets[k][i] for i in keep] for k in ("boxes", "scores", "labels")}


def disagreement(
    teacher: dict[str, dict[str, list]],
    student: dict[str, dict[str, list]],
    frames: Iterable[str],
    iou: float,
    student_threshold: dict[str, float],
) -> dict[str, float]:
    """frame_disagreement per frame; student boxes below their class's threshold don't count."""
    return {
        f: frame_disagreement(
            teacher.get(f, EMPTY), keep_sure(student.get(f, EMPTY), student_threshold), iou
        )
        for f in frames
    }
