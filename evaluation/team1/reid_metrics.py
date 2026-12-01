"""Re-ID scoring: mAP and CMC (rank-k) for query vs. gallery, as in the MEVID paper.

Pure numpy so CI can test it. Follows the standard video re-ID protocol used by the MEVID baselines
(Kitware/MEVID, CAL/tools/eval_metrics.py): for each query, gallery items with the same person ID
from the SAME camera are ignored ("junk"), and the correct matches are same-ID items from other
cameras.

Modes (MEVID reports all three):
  - "standard": every same-ID item from another camera counts as a correct match.
  - "same_outfit": only same-ID items wearing the SAME outfit count; changed-outfit items are junk.
  - "changed_outfit": only same-ID items in a DIFFERENT outfit count; same-outfit items are junk.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Mode = Literal["standard", "same_outfit", "changed_outfit"]
MODES: tuple[Mode, ...] = ("standard", "same_outfit", "changed_outfit")


def _ap_cmc(order: np.ndarray, good: np.ndarray, junk: np.ndarray) -> tuple[float, np.ndarray]:
    """AP and CMC curve for one query, given the gallery order (best first)."""
    order = order[~np.isin(order, junk)]
    hits = np.isin(order, good)
    cmc = np.zeros(len(order))
    rows = np.flatnonzero(hits)
    cmc[rows[0] :] = 1.0
    precision_at_hits = np.arange(1, len(rows) + 1) / (rows + 1)
    return float(precision_at_hits.mean()), cmc


def evaluate(
    distmat: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_cams: np.ndarray,
    g_cams: np.ndarray,
    q_outfits: np.ndarray | None = None,
    g_outfits: np.ndarray | None = None,
    mode: Mode = "standard",
    ranks: tuple[int, ...] = (1, 5, 10, 20),
) -> dict[str, float]:
    """Score a (num_query, num_gallery) distance matrix (smaller = more similar).

    Returns {"mAP", "rank1", "rank5", ..., "num_valid_queries"}; metrics are in [0, 1].
    Queries with no correct match in the gallery (under this mode) are skipped, as in MEVID.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode != "standard" and (q_outfits is None or g_outfits is None):
        raise ValueError(f"mode {mode!r} needs q_outfits and g_outfits")
    num_q, num_g = distmat.shape
    if len(q_pids) != num_q or len(g_pids) != num_g:
        raise ValueError("pid arrays must match the distance matrix shape")

    orders = np.argsort(distmat, axis=1, kind="stable")
    aps, cmc_sum, valid = [], np.zeros(num_g), 0
    for i in range(num_q):
        same_id = g_pids == q_pids[i]
        same_cam = g_cams == q_cams[i]
        good_mask = same_id & ~same_cam
        junk_mask = same_id & same_cam
        if mode != "standard":
            same_outfit = g_outfits == q_outfits[i]
            wrong = ~same_outfit if mode == "same_outfit" else same_outfit
            junk_mask |= same_id & wrong
            good_mask &= ~wrong
        good, junk = np.flatnonzero(good_mask), np.flatnonzero(junk_mask)
        if good.size == 0:
            continue
        ap, cmc = _ap_cmc(orders[i], good, junk)
        aps.append(ap)
        cmc_sum[: len(cmc)] += cmc
        cmc_sum[len(cmc) :] += 1.0  # a hit was already found before the removed junk tail
        valid += 1

    if valid == 0:
        raise ValueError("no query has a correct match in the gallery")
    cmc_mean = cmc_sum / valid
    out = {"mAP": float(np.mean(aps)), "num_valid_queries": float(valid)}
    for r in ranks:
        out[f"rank{r}"] = float(cmc_mean[min(r, num_g) - 1])
    return out


def cosine_distmat(q_feats: np.ndarray, g_feats: np.ndarray) -> np.ndarray:
    """1 - cosine similarity. Features are L2-normalised here, so the caller doesn't have to."""
    q = q_feats / np.clip(np.linalg.norm(q_feats, axis=1, keepdims=True), 1e-12, None)
    g = g_feats / np.clip(np.linalg.norm(g_feats, axis=1, keepdims=True), 1e-12, None)
    return 1.0 - q @ g.T
