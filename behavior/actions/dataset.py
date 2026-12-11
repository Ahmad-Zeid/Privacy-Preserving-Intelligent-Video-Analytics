"""Torch dataset over the .npz pose files written by pose_extract.py.

Windows are cut by the same `windows.build_window` used in deployment: training draws a random
window end inside each annotated activity, evaluation the centred one (`windows.training_t_end`).
Optional temporal thinning of training windows: `data.augment.thinning` (thinning.py).
The activity is `activity_t` when the pose file has it (P2's annotated span); older files without it
fall back to the span of their sampled frames.
The person-size bin of an evaluation sample is the median box height of its evaluation window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from behavior.actions.thinning import maybe_thin
from behavior.actions.windows import build_window, encode, height_bin, training_t_end


class PoseSample:
    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.sample_id = path.stem
        self.times = z["times"]
        self.kpts = z["kpts"]
        self.person_boxes = z["person_boxes"]
        self.object_candidates = z["object_candidates"]
        self.label, self.split = str(z["label"]), str(z["split"])
        self.video = str(z["video"])
        self.object_source, self.pose_model = str(z["object_source"]), str(z["pose_model"])
        at = z["activity_t"] if "activity_t" in z.files else np.full(2, np.nan)
        self.activity_t = (
            (float(at[0]), float(at[1]))
            if np.isfinite(at).all()
            else (float(self.times[0]), float(self.times[-1]))
        )

    def window(self, data_cfg: dict, rng: np.random.Generator | None = None):
        t_end = training_t_end(*self.activity_t, data_cfg, rng)
        return t_end, build_window(
            self.times, self.kpts, self.person_boxes, self.object_candidates, t_end, data_cfg
        )


class PoseClips(Dataset):
    """Samples of one split. Labels outside `classes` are dropped (classes too rare to keep).

    `data.min_pose_points` (default 0 = keep all): samples whose centred window has fewer grid
    points with a full pose are dropped, in every split alike; how many is kept in `dropped`.

    Empty skeleton sequences (no posed grid point in the centred window) never reach the model:
    in training they are dropped (`dropped["empty"]`), and a random training window that comes out
    empty is replaced by the sample's centred one. In evaluation they stay, so metrics keep their
    denominators and rows stay aligned for fusion, and are flagged in `empty`: train.py gives them
    uniform probabilities and scores them as abstentions (wrong), as deployment skips windows with
    fewer than `inference.min_pose_frames` posed points."""

    def __init__(
        self,
        pose_dir: str | Path,
        split: str,
        classes: list[str],
        data_cfg: dict,
        train: bool = False,
    ):
        self.cfg, self.train = data_cfg, train
        self.class_index = {c: i for i, c in enumerate(classes)}
        self.samples = [
            s
            for s in (PoseSample(p) for p in sorted(Path(pose_dir).glob("*.npz")))
            if s.split == split and s.label in self.class_index
        ]
        self.eval_windows = [s.window(data_cfg) for s in self.samples]  # centred, deterministic
        k = data_cfg.get("min_pose_points", 0)
        keep = [w.pose_frames() >= k for _, w in self.eval_windows]
        self.dropped = {"min_pose_points": k, "n": int(len(keep) - sum(keep))}
        self.samples = [s for s, ok in zip(self.samples, keep, strict=True) if ok]
        self.eval_windows = [w for w, ok in zip(self.eval_windows, keep, strict=True) if ok]
        empty = [w.pose_frames() == 0 for _, w in self.eval_windows]
        self.dropped["empty"] = int(sum(empty)) if train else 0
        if train:
            self.samples = [s for s, e in zip(self.samples, empty, strict=True) if not e]
            self.eval_windows = [w for w, e in zip(self.eval_windows, empty, strict=True) if not e]
            empty = [False] * len(self.samples)
        self.empty = np.array(empty, dtype=bool)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        s, dc = self.samples[i], self.cfg
        if self.train:
            # Seeded from torch's RNG, which the DataLoader seeds per worker from its generator,
            # so augmentation is reproducible for a fixed seed and never repeats across workers.
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
            w = self.train_window(i, rng)
            aug = dc["augment"]
            flip = bool(rng.random() < aug["flip_prob"])
            w = maybe_thin(w, aug.get("thinning"), rng)  # training only; none: no draw
            x = encode(
                w,
                dc["min_keypoint_conf"],
                dc["object_nodes"],
                flip=flip,
                scale_jitter=aug["scale_jitter"],
                rng=rng,
            )
        else:
            x = encode(self.eval_windows[i][1], dc["min_keypoint_conf"], dc["object_nodes"])
        return torch.from_numpy(x), self.class_index[s.label]

    def train_window(self, i: int, rng: np.random.Generator):
        """The training window of sample i before thinning and encoding: a random window end
        inside the activity; an all-empty draw is replaced by the centred window."""
        _, w = self.samples[i].window(self.cfg, rng)
        return w if w.pose_frames() > 0 else self.eval_windows[i][1]

    @property
    def labels(self) -> np.ndarray:
        return np.array([self.class_index[s.label] for s in self.samples], dtype=np.int64)

    @property
    def sample_ids(self) -> list[str]:
        return [s.sample_id for s in self.samples]

    @property
    def window_ends(self) -> np.ndarray:
        return np.array([t for t, _ in self.eval_windows], dtype=float)

    @property
    def height_bins(self) -> list[str]:
        edges = self.cfg["height_bins_px"]
        return [height_bin(w.person_height_px(), edges) for _, w in self.eval_windows]


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights total / (K * count_c); 0 for classes absent from training."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    k = max(int((counts > 0).sum()), 1)
    w = np.where(counts > 0, counts.sum() / (k * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)
