"""Turn one person's track window into the model input. Numpy only (no torch), shared by training
and by the pipeline so both see exactly the same normalisation.

A window = keypoints (T, 17, 3) as [x, y, conf] in pixels, the person's boxes (T, 4), and the
interacting object's boxes (T, 4), NaN where there is no object. Output: (3, T_out, 19) float32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from behavior.actions.graph import (
    L_HIP,
    NUM_JOINTS,
    NUM_NODES,
    OBJ_BR,
    OBJ_TL,
    R_HIP,
    flip_permutation,
)


@dataclass
class PoseWindow:
    kpts: np.ndarray  # (T, 17, 3) pixels + confidence; NaN rows = no pose that frame
    person_boxes: np.ndarray  # (T, 4)
    object_boxes: np.ndarray  # (T, 4), NaN = no object that frame

    def person_height_px(self) -> float:
        h = self.person_boxes[:, 3] - self.person_boxes[:, 1]
        h = h[np.isfinite(h)]
        return float(np.median(h)) if len(h) else 0.0


def resample_indices(n: int, t_out: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """t_out frame indices spread evenly over n frames; with `rng`, jitter within each segment."""
    if n <= 0:
        raise ValueError("empty window")
    edges = np.linspace(0, n, t_out + 1)
    if rng is None:
        idx = (edges[:-1] + edges[1:]) / 2
    else:
        idx = edges[:-1] + rng.random(t_out) * (edges[1:] - edges[:-1])
    return np.clip(idx.astype(int), 0, n - 1)


def encode(
    w: PoseWindow,
    t_out: int,
    min_conf: float,
    rng: np.random.Generator | None = None,
    flip: bool = False,
    scale_jitter: float = 0.0,
    use_object: bool = True,
) -> np.ndarray:
    """(3, t_out, 19): coordinates centred on the mid-hip of the first frame with a pose and scaled
    by the person's median box height, so the model sees motion and body shape, not where in the
    image or how far from the camera the person is. Joints below `min_conf` become (0, 0, 0).
    `use_object=False` leaves the two object nodes empty (the skeleton-only ablation)."""
    idx = resample_indices(len(w.kpts), t_out, rng)
    k = np.nan_to_num(w.kpts[idx].astype(np.float32), nan=0.0)  # (T, 17, 3)
    ob = w.object_boxes[idx].astype(np.float32)

    nodes = np.zeros((t_out, NUM_NODES, 3), np.float32)
    nodes[:, :NUM_JOINTS] = k
    have_obj = np.isfinite(ob).all(axis=1) & use_object
    nodes[have_obj, OBJ_TL, :2] = ob[have_obj, :2]
    nodes[have_obj, OBJ_BR, :2] = ob[have_obj, 2:]
    nodes[have_obj, OBJ_TL:, 2] = 1.0
    nodes[:, :NUM_JOINTS, 2] *= nodes[:, :NUM_JOINTS, 2] >= min_conf  # drop unreliable joints

    hips_ok = (nodes[:, L_HIP, 2] > 0) & (nodes[:, R_HIP, 2] > 0)
    if hips_ok.any():
        f = int(np.argmax(hips_ok))
        centre = (nodes[f, L_HIP, :2] + nodes[f, R_HIP, :2]) / 2
    else:  # no hips seen: fall back to the bottom-centre of the first person box
        b = w.person_boxes[idx[0]]
        centre = np.array([(b[0] + b[2]) / 2, b[3]], np.float32)
    scale = max(w.person_height_px(), 1.0)
    if rng is not None and scale_jitter > 0:
        scale *= 1.0 + rng.uniform(-scale_jitter, scale_jitter)

    valid = nodes[..., 2] > 0
    nodes[..., :2] = np.where(valid[..., None], (nodes[..., :2] - centre) / scale, 0.0)
    if flip:
        nodes = nodes[:, flip_permutation()]
        nodes[..., 0] *= -1
        # Flipping swaps which corner is left; keep TL = smaller x.
        tl, br = nodes[:, OBJ_TL].copy(), nodes[:, OBJ_BR].copy()
        nodes[:, OBJ_TL, 0], nodes[:, OBJ_BR, 0] = br[:, 0], tl[:, 0]
    return np.ascontiguousarray(nodes.transpose(2, 0, 1))  # (3, T, V)


def height_bin(height_px: float, edges: list[float]) -> str:
    """Label for the person-height ablation, e.g. edges [100, 200] -> '<100', '100-200', '>=200'."""
    for lo, hi in zip([None, *edges], [*edges, None], strict=True):
        if (lo is None or height_px >= lo) and (hi is None or height_px < hi):
            if lo is None:
                return f"<{hi:g}"
            return f">={lo:g}" if hi is None else f"{lo:g}-{hi:g}"
    raise AssertionError("unreachable")
