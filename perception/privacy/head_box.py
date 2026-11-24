"""Where to blur: a head box from COCO-17 keypoints, with an over-blurring fallback.

Pure numpy so it is testable without the pose model. Errs on the side of blurring too much.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HEAD_JOINTS = [0, 1, 2, 3, 4]  # nose, left eye, right eye, left ear, right ear
L_SHOULDER, R_SHOULDER = 5, 6


def head_box(
    kpts: np.ndarray, scores: np.ndarray, person: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, bool]:
    """Return ([x1, y1, x2, y2], from_keypoints) for one person.

    kpts: (17, 2) pixel coordinates; scores: (17,); person: [x1, y1, x2, y2].
    cfg: `privacy` section of configs/perception.yaml.
    """
    thr = cfg["keypoint_threshold"]
    hb = cfg["head_box"]
    x1, y1, x2, y2 = (float(v) for v in person)
    bw, bh = x2 - x1, y2 - y1

    ok = scores[HEAD_JOINTS] > thr
    if not ok.any():
        return np.array([x1, y1, x2, y1 + hb["fallback_top_fraction"] * bh]), False

    pts = kpts[HEAD_JOINTS][ok]
    shoulders_ok = scores[L_SHOULDER] > thr and scores[R_SHOULDER] > thr
    ref = float(np.linalg.norm(kpts[L_SHOULDER] - kpts[R_SHOULDER])) if shoulders_ok else 0.2 * bh

    # Drop stray head joints (e.g. an "ear" predicted on the chest) far from the others.
    med = np.median(pts, axis=0)
    kept = pts[np.linalg.norm(pts - med, axis=1) <= max(ref, 10.0)]
    if len(kept) == 0:
        kept = med[None]
    cx, cy = kept.mean(axis=0)
    span = float(np.ptp(kept, axis=0).max()) if len(kept) > 1 else 0.0

    s = max(
        hb["size_vs_joint_span"] * span,
        hb["size_vs_shoulders"] * ref,
        hb["size_vs_person_height"] * bh,
    )
    s = min(s, 0.6 * max(bw, bh))  # a head is never bigger than about half the person
    # Face joints sit off-centre when the head is turned, so pad on all sides (more above).
    return np.array([cx - 0.7 * s, cy - 0.8 * s, cx + 0.7 * s, cy + 0.6 * s]), True


def clip_box(box: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """Clip to the image; None if nothing is left."""
    b = np.clip(np.asarray(box, dtype=float), 0, [width, height, width, height])
    if b[2] - b[0] < 1 or b[3] - b[1] < 1:
        return None
    return b
