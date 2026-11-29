"""Torch dataset over the .npz pose files written by pose_extract.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from behavior.actions.windows import PoseWindow, encode, height_bin


def load_window(path: Path) -> tuple[PoseWindow, str, str]:
    z = np.load(path, allow_pickle=False)
    w = PoseWindow(z["kpts"], z["person_boxes"], z["object_boxes"])
    return w, str(z["label"]), str(z["split"])


class PoseClips(Dataset):
    """Samples of one split. Labels outside `classes` are dropped (classes too rare to keep)."""

    def __init__(
        self,
        pose_dir: str | Path,
        split: str,
        classes: list[str],
        data_cfg: dict,
        train: bool = False,
        seed: int = 0,
    ):
        self.cfg, self.train = data_cfg, train
        self.class_index = {c: i for i, c in enumerate(classes)}
        self.items: list[tuple[str, PoseWindow, int, str]] = []
        for p in sorted(Path(pose_dir).glob("*.npz")):
            w, label, s = load_window(p)
            if s == split and label in self.class_index:
                hb = height_bin(w.person_height_px(), data_cfg["height_bins_px"])
                self.items.append((p.stem, w, self.class_index[label], hb))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        _, w, y, _ = self.items[i]
        aug = self.cfg["augment"] if self.train else {}
        x = encode(
            w,
            self.cfg["frames"],
            self.cfg["min_keypoint_conf"],
            rng=self.rng if self.train else None,
            flip=bool(aug) and self.rng.random() < aug["flip_prob"],
            scale_jitter=aug.get("scale_jitter", 0.0),
            use_object=self.cfg["object_nodes"],
        )
        return torch.from_numpy(x), y

    @property
    def labels(self) -> np.ndarray:
        return np.array([y for _, _, y, _ in self.items], dtype=np.int64)

    @property
    def sample_ids(self) -> list[str]:
        return [s for s, _, _, _ in self.items]

    @property
    def height_bins(self) -> list[str]:
        return [h for _, _, _, h in self.items]


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights total / (K * count_c); 0 for absent classes (MEVA is skewed)."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / max((counts > 0).sum(), 1), 0.0)
    return torch.tensor(w, dtype=torch.float32)
