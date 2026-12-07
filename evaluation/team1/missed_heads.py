"""Missed-head rate (P3): how often a real head is NOT hidden by the pipeline's blur.

A labeled head counts as blurred when at least `min_coverage` of its area lies inside the union of
the blur boxes in its frame. missed-head rate = heads not blurred / all labeled heads, with a 95%
Wilson interval (the sample is small, so the range matters as much as the rate).

Ground truth, best first:
  - "head" boxes labeled by hand (CVAT), one per visible head, back of the head included;
  - otherwise a proxy: the top `proxy_top_fraction` of every hand-labeled person box. Weaker: it
    assumes people stand upright, so it says little about sitting, bending or occluded people.

Misses are also split by whether the detector found the person (labeled person matched to a
detection at IoU >= `match_iou`; for hand-drawn heads, head centre inside a detected person): a
miss on a found person is the blur's fault, a miss on a person never found is the detector's.

Pure numpy, so CI can test it. Running the detector and the blur on images is in
`perception/privacy/eval_missed_heads.py`.
"""

from __future__ import annotations

import math

import numpy as np


def covered_fraction(box: np.ndarray, blur_boxes: np.ndarray) -> float:
    """Share of `box` [x1, y1, x2, y2] covered by the union of `blur_boxes` (M, 4). Exact."""
    x1, y1, x2, y2 = (float(v) for v in box)
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 0.0
    b = np.asarray(blur_boxes, dtype=float).reshape(-1, 4)
    b = np.clip(b, [x1, y1, x1, y1], [x2, y2, x2, y2])  # only the part inside the head box counts
    b = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
    if len(b) == 0:
        return 0.0
    # Cut the head box along every blur edge: each small cell is fully inside a blur box or not.
    xs = np.unique(np.concatenate([[x1, x2], b[:, 0], b[:, 2]]))
    ys = np.unique(np.concatenate([[y1, y2], b[:, 1], b[:, 3]]))
    cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    inside = (
        (b[:, None, None, 0] <= cx[None, None, :])
        & (cx[None, None, :] <= b[:, None, None, 2])
        & (b[:, None, None, 1] <= cy[None, :, None])
        & (cy[None, :, None] <= b[:, None, None, 3])
    ).any(axis=0)
    cell_area = np.diff(ys)[:, None] * np.diff(xs)[None, :]
    return float((cell_area * inside).sum() / area)


def proxy_heads(person_boxes: np.ndarray, top_fraction: float) -> np.ndarray:
    """Stand-in head boxes: the top `top_fraction` of each person box (N, 4)."""
    p = np.asarray(person_boxes, dtype=float).reshape(-1, 4)
    out = p.copy()
    out[:, 3] = p[:, 1] + top_fraction * (p[:, 3] - p[:, 1])
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N, 4) with every box in b (M, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def matched_by_detection(gt: np.ndarray, det: np.ndarray, min_iou: float) -> np.ndarray:
    """Which labeled people the detector found: greedy one-to-one matching, best IoU first."""
    iou = iou_matrix(gt, det)
    found = np.zeros(len(iou), dtype=bool)
    if iou.size == 0:
        return found
    used = np.zeros(iou.shape[1], dtype=bool)
    for flat in np.argsort(-iou, axis=None):
        i, j = divmod(int(flat), iou.shape[1])
        if iou[i, j] < min_iou:
            break
        if not found[i] and not used[j]:
            found[i], used[j] = True, True
    return found


def head_inside_detection(heads: np.ndarray, det: np.ndarray) -> np.ndarray:
    """For hand-drawn heads (no person attached): is the head's centre inside a detected person?"""
    h, d = np.asarray(heads, float).reshape(-1, 4), np.asarray(det, float).reshape(-1, 4)
    cx, cy = (h[:, 0] + h[:, 2]) / 2, (h[:, 1] + h[:, 3]) / 2
    inside = (d[None, :, 0] <= cx[:, None]) & (cx[:, None] <= d[None, :, 2])
    inside &= (d[None, :, 1] <= cy[:, None]) & (cy[:, None] <= d[None, :, 3])
    return inside.any(axis=1)


def missed_head_rate(
    gt_heads: list[np.ndarray],
    blur_boxes: list[np.ndarray],
    min_coverage: float,
    size_edges_px: list[float] | None = None,
    detected: list[np.ndarray] | None = None,
) -> dict:
    """Score every image: gt_heads[i] (N_i, 4) against blur_boxes[i] (M_i, 4).

    Returns the rate, counts, Wilson interval, and the same per head height bucket
    (`size_edges_px` [10, 20] -> heads under 10 px tall, 10-20 px, 20 px and over). With
    `detected` (one bool per head: did the detector find that person?), also the split
    "person found by the detector" vs "person not found", to tell detector misses from blur misses.
    """
    if len(gt_heads) != len(blur_boxes):
        raise ValueError("need one list of blur boxes per image")
    edges = list(size_edges_px or [])
    cover, heights, found = [], [], []
    for i, (heads, blur) in enumerate(zip(gt_heads, blur_boxes, strict=True)):
        heads = np.asarray(heads, dtype=float).reshape(-1, 4)
        for h in heads:
            cover.append(covered_fraction(h, blur))
            heights.append(h[3] - h[1])
        if detected is not None:
            if len(detected[i]) != len(heads):
                raise ValueError("need one detected flag per head")
            found.extend(bool(f) for f in detected[i])
    cover, heights = np.array(cover), np.array(heights)
    missed = cover < min_coverage

    def stats(mask: np.ndarray) -> dict:
        n, k = int(mask.sum()), int((missed & mask).sum())
        if n == 0:  # None, not NaN: keeps metrics.json valid JSON
            return {"heads": 0, "missed": 0, "rate": None, "ci95": None}
        return {"heads": n, "missed": k, "rate": k / n, "ci95": list(wilson(k, n))}

    out = stats(np.ones(len(cover), dtype=bool))
    out["min_coverage"] = min_coverage
    out["mean_coverage"] = float(cover.mean()) if len(cover) else None
    bounds = [0.0, *edges, math.inf]
    out["by_head_height_px"] = {
        f"{lo:g}-{hi:g}": stats((heights >= lo) & (heights < hi))
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
    }
    if detected is not None:
        f = np.array(found, dtype=bool)
        out["by_detection"] = {"person_detected": stats(f), "person_not_detected": stats(~f)}
    return out
