"""Track-centred clip dataset for MEVA action recognition (P2 systems piece).

Reads meva_windows_<version>.jsonl produced by data/scripts/build_manifest.py
and returns video frames as uint8 tensors. Intentionally model-agnostic: each
model script (mvit.py, qwen.py) applies its own normalisation and temporal
sampling on top.

Shared with P1: person_boxes are kept in every item so the keypoint model can
run its own pose extraction on the same windows without re-loading the manifest.

Requires: opencv-python-headless (behavior extra).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# ── label map (matches CLASSES in data/scripts/make_split.py) ───────────────

# must match P1's configs/actions/stgcn_pose.yaml order
# (phone excluded; enter/exit added at positions 4-5)
LABEL_TO_IDX: dict[str, int] = {
    "pick_up": 0,
    "put_down": 1,
    "carry": 2,
    "transfer": 3,
    "enter": 4,
    "exit": 5,
    "sit_down": 6,
    "stand_up": 7,
}
IDX_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_TO_IDX.items()}
NUM_CLASSES: int = len(LABEL_TO_IDX)

_PAD = 0.2  # fraction of person-box size added as padding around the crop


# ── low-level helpers ────────────────────────────────────────────────────────


def read_frames(video_path: str | Path, frame_indices: list[int]) -> np.ndarray:
    """Read specific frames by 0-based index from a video file.

    Seeks directly to each frame so we never decode the whole clip.
    Returns uint8 RGB array [T, H, W, 3]. Missing frames are filled with zeros.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    buf: dict[int, np.ndarray] = {}
    prev = -2
    for idx in sorted(set(frame_indices)):
        if idx != prev + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        if ok:
            buf[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        prev = idx
    cap.release()

    if not buf:
        raise RuntimeError(f"No frames read from {video_path} at indices {frame_indices[:5]}…")

    h, w = next(iter(buf.values())).shape[:2]
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    return np.stack([buf.get(i, blank) for i in frame_indices])


def crop_person_region(
    frames: np.ndarray,
    person_boxes: list[list[float] | None],
    pad: float = _PAD,
) -> np.ndarray:
    """Crop a fixed region around the person across all frames.

    Uses the union of all non-null boxes so the person stays centred even
    when the annotated box shifts slightly between frames. If no box is
    available the full frame is returned unchanged.

    Args:
        frames: uint8 [T, H, W, 3]
        person_boxes: list of [x1, y1, x2, y2] or None, length T
        pad: fraction of box dimensions added as spatial padding

    Returns:
        uint8 [T, H', W', 3]
    """
    T, H, W = frames.shape[:3]
    valid = [b for b in person_boxes if b is not None]
    if not valid:
        return frames

    x1s, y1s, x2s, y2s = zip(*valid, strict=True)
    x1, y1, x2, y2 = min(x1s), min(y1s), max(x2s), max(y2s)
    pw = int((x2 - x1) * pad)
    ph = int((y2 - y1) * pad)
    cx1 = max(0, int(x1) - pw)
    cy1 = max(0, int(y1) - ph)
    cx2 = min(W, int(x2) + pw)
    cy2 = min(H, int(y2) + ph)

    return frames[:, cy1:cy2, cx1:cx2, :]


# ── dataset ──────────────────────────────────────────────────────────────────


class ClipDataset(Dataset):
    """PyTorch Dataset over MEVA action windows.

    Args:
        manifest_path: path to meva_windows_<version>.jsonl
        data_root: root directory; ``video`` paths in the manifest are relative to this
        split: "train", "val", or "test"; None loads all splits
        img_size: each frame is resized to (img_size, img_size) before returning
        crop_person: if True, crop frames to the padded person bounding-box region
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        split: str | None = None,
        img_size: int = 224,
        crop_person: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.crop_person = crop_person

        with open(manifest_path) as f:
            all_samples = [json.loads(line) for line in f if line.strip()]

        self.samples: list[dict[str, Any]] = (
            all_samples if split is None else [s for s in all_samples if s["split"] == split]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        video_path = self.data_root / s["video"]

        frames = read_frames(video_path, s["frames"])  # [T, H, W, 3] uint8

        if self.crop_person:
            frames = crop_person_region(frames, s["person_boxes"])

        if frames.shape[1] != self.img_size or frames.shape[2] != self.img_size:
            frames = np.stack(
                [
                    cv2.resize(f, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                    for f in frames
                ]
            )

        # [T, H, W, 3] uint8 → [T, 3, H, W] float32 in [0, 1]
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255.0)

        return {
            "frames": tensor,  # [T, 3, H, W] float32
            "label": LABEL_TO_IDX.get(s["label"], -1),  # int
            "sample_id": s["sample_id"],  # str
            "person_boxes": s["person_boxes"],  # list[box|None], for P1
            "split": s["split"],
        }


def load_manifest(
    manifest_path: str | Path,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Return raw manifest records, optionally filtered by split.

    Useful for scripts that need metadata without loading video frames.
    """
    with open(manifest_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows if split is None else [r for r in rows if r["split"] == split]
