"""Model inputs from person tracks: ONE code path for training and deployment.

Training (MEVA windows from pose_extract.py) and deployment (tracks.jsonl in predict.py) both call
`build_window` then `encode`, so equal observations give equal tensors (tested in
tests/test_actions.py::test_training_and_deployment_paths_give_identical_tensors).

- Time: a window is `frames` grid points at `fps`, ending at `t_end`, built from observation
  timestamps (not frame counts). A grid point with no observation within half a frame period is
  missing (NaN), so dropped frames and irregular timestamps keep the real time scale.
- Object: per grid point, `select_object` picks the candidate box nearest to the person's foot
  point within `object_max_distance_m`. It never sees the action label, and candidates are whatever
  is tracked in that frame (deployment: every non-person track; training: the manifest's
  `object_candidates`, which must come from a label-free source, see pose_extract.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from behavior.actions.graph import (
    L_HIP,
    NUM_JOINTS,
    OBJ_BR,
    OBJ_TL,
    R_HIP,
    flip_permutation,
    num_nodes,
)
from behavior.ownership.nearest_person import foot, px_per_m


@dataclass
class PoseWindow:
    kpts: np.ndarray  # (T, 17, 3) [x, y, score] in original video pixels; NaN = no pose
    person_boxes: np.ndarray  # (T, 4) original video pixels; NaN = person not observed
    object_boxes: np.ndarray  # (T, 4); NaN = no object selected

    def person_height_px(self) -> float:
        """Window-level person size: median box height over observed grid points."""
        h = self.person_boxes[:, 3] - self.person_boxes[:, 1]
        h = h[np.isfinite(h)]
        return float(np.median(h)) if len(h) else 0.0

    def pose_frames(self) -> int:
        return int(np.isfinite(self.kpts[:, :, 0]).all(axis=1).sum())


def window_seconds(data_cfg: dict) -> float:
    return (data_cfg["frames"] - 1) / data_cfg["fps"]


def select_object(
    person_box, candidates: np.ndarray, max_m: float, person_height_m: float
) -> np.ndarray | None:
    """Nearest candidate (foot point to foot point, in metres estimated from the person's box
    height) within max_m, else None. `candidates` is (K, 4) with NaN rows as padding."""
    if candidates is None or len(candidates) == 0 or not np.isfinite(person_box).all():
        return None
    best, best_d = None, max_m
    scale = px_per_m(person_box, person_height_m)
    pf = foot(person_box)
    for c in candidates:
        if not np.isfinite(c).all():
            continue
        d = float(np.linalg.norm(foot(c) - pf)) / scale
        if d <= best_d:
            best, best_d = np.asarray(c, dtype=np.float32), d
    return best


def build_window(
    times: np.ndarray,
    kpts: np.ndarray,
    person_boxes: np.ndarray,
    object_candidates: np.ndarray | None,
    t_end: float,
    data_cfg: dict,
) -> PoseWindow:
    """Sample one person's observations onto the window's time grid.

    times (N,) seconds, increasing; kpts (N, 17, 3) NaN where no pose; person_boxes (N, 4);
    object_candidates (N, K, 4) NaN-padded, or None.
    """
    t_n, fps = data_cfg["frames"], data_cfg["fps"]
    grid = t_end - np.arange(t_n - 1, -1, -1) / fps
    k = np.full((t_n, NUM_JOINTS, 3), np.nan, np.float32)
    pb = np.full((t_n, 4), np.nan, np.float32)
    ob = np.full((t_n, 4), np.nan, np.float32)
    times = np.asarray(times, dtype=float)
    for g, tg in enumerate(grid):
        if not len(times):
            break
        j = int(np.searchsorted(times, tg))
        near = [i for i in (j - 1, j) if 0 <= i < len(times)]
        i = min(near, key=lambda n: abs(times[n] - tg))
        if abs(times[i] - tg) > 0.5 / fps + 1e-6:
            continue  # nothing observed at this grid point
        k[g], pb[g] = kpts[i], person_boxes[i]
        if data_cfg["object_nodes"] and object_candidates is not None:
            o = select_object(
                person_boxes[i],
                object_candidates[i],
                data_cfg["object_max_distance_m"],
                data_cfg["person_height_m"],
            )
            if o is not None:
                ob[g] = o
    return PoseWindow(k, pb, ob)


def training_t_end(t0: float, t1: float, data_cfg: dict, rng: np.random.Generator | None) -> float:
    """Where a window ends inside an annotated activity [t0, t1]: fully inside it when the activity
    is longer than the window, otherwise covering all of it. Random in training, else centred."""
    w = window_seconds(data_cfg)
    lo, hi = min(t0 + w, t1), max(t0 + w, t1)
    return float(rng.uniform(lo, hi)) if rng is not None else (lo + hi) / 2


def encode(
    w: PoseWindow,
    min_conf: float,
    use_object: bool,
    flip: bool = False,
    scale_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """(3, T, V) float32 with V = 17 (pose) or 19 (pose + object).

    Coordinates are centred on the mid-hip of the first grid point with both hips and divided by the
    window's median person box height, so the model sees motion and body shape, not image position
    or camera distance. Joints below `min_conf` and missing grid points are (0, 0, 0)."""
    t_n = len(w.kpts)
    v = num_nodes(use_object)
    nodes = np.zeros((t_n, v, 3), np.float32)
    nodes[:, :NUM_JOINTS] = np.nan_to_num(w.kpts, nan=0.0)
    if use_object:
        have = np.isfinite(w.object_boxes).all(axis=1)
        nodes[have, OBJ_TL, :2] = w.object_boxes[have, :2]
        nodes[have, OBJ_BR, :2] = w.object_boxes[have, 2:]
        nodes[have, OBJ_TL:, 2] = 1.0
    nodes[:, :NUM_JOINTS, 2] *= nodes[:, :NUM_JOINTS, 2] >= min_conf

    hips = (nodes[:, L_HIP, 2] > 0) & (nodes[:, R_HIP, 2] > 0)
    if hips.any():
        f = int(np.argmax(hips))
        centre = (nodes[f, L_HIP, :2] + nodes[f, R_HIP, :2]) / 2
    else:  # no hips: bottom-centre of the first observed person box
        obs = np.isfinite(w.person_boxes).all(axis=1)
        b = w.person_boxes[int(np.argmax(obs))] if obs.any() else np.zeros(4, np.float32)
        centre = np.array([(b[0] + b[2]) / 2, b[3]], np.float32)
    scale = max(w.person_height_px(), 1.0)
    if rng is not None and scale_jitter > 0:
        scale *= 1.0 + rng.uniform(-scale_jitter, scale_jitter)

    valid = nodes[..., 2] > 0
    nodes[..., :2] = np.where(valid[..., None], (nodes[..., :2] - centre) / scale, 0.0)
    if flip:
        nodes = nodes[:, flip_permutation(v)]
        nodes[..., 0] *= -1
        if use_object:  # mirrored box: keep TL = smaller x
            tl, br = nodes[:, OBJ_TL, 0].copy(), nodes[:, OBJ_BR, 0].copy()
            nodes[:, OBJ_TL, 0], nodes[:, OBJ_BR, 0] = br, tl
    return np.ascontiguousarray(nodes.transpose(2, 0, 1))


def height_bin(height_px: float, edges: list[float]) -> str:
    """Label for the person-size ablation, e.g. edges [100, 200] -> '<100', '100-200', '>=200'."""
    for lo, hi in zip([None, *edges], [*edges, None], strict=True):
        if (lo is None or height_px >= lo) and (hi is None or height_px < hi):
            if lo is None:
                return f"<{hi:g}"
            return f">={lo:g}" if hi is None else f"{lo:g}-{hi:g}"
    raise AssertionError("unreachable")
