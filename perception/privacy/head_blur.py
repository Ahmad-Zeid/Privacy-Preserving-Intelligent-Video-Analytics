"""Pose (RTMPose via rtmlib) + head blur. Runs BEFORE tracking and every downstream model."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from perception.privacy.head_box import clip_box, head_box

NUM_KEYPOINTS = 17


def blur_region(img: np.ndarray, box: np.ndarray, cfg: dict[str, Any]) -> None:
    """Destroy detail in place: pixelate to a few blocks, then a heavy Gaussian blur."""
    x1, y1, x2, y2 = np.round(box).astype(int)
    roi = img[y1:y2, x1:x2]
    if roi.shape[0] < 2 or roi.shape[1] < 2:
        return
    n = cfg["pixelate_blocks"]
    small = cv2.resize(roi, (n, n), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    roi[:] = cv2.GaussianBlur(big, (0, 0), cfg["gaussian_sigma"])


def blur_crop_head(crop: np.ndarray, top_fraction: float, blur_cfg: dict[str, Any]) -> np.ndarray:
    """Blur the top `top_fraction` of a person crop (copy), with the same blur as the pipeline.

    Used for the re-ID "heads blurred" ablation on MEVID crops, which are tight person boxes, so the
    head sits in the top part. Same over-blurring fallback the pipeline uses when no head joint is
    found (`head_box.fallback_top_fraction`), with no pose model, so it is fast over 100k crops.
    """
    out = crop.copy()
    h, w = out.shape[:2]
    blur_region(out, np.array([0, 0, w, max(2, round(top_fraction * h))]), blur_cfg)
    return out


def pose_device(wanted: str) -> str:
    """With "auto": the GPU if onnxruntime can use one (onnxruntime-gpu with CUDA), else the CPU."""
    if wanted != "auto":
        return wanted
    import onnxruntime

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return "cpu"
    if hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()  # CUDA and cuDNN from the PyTorch install
    return "cuda"


class HeadBlurrer:
    def __init__(self, cfg: dict[str, Any]):
        from rtmlib import RTMPose

        self.cfg = cfg
        self.pose = RTMPose(
            cfg["pose_model"],
            model_input_size=tuple(cfg["pose_input_size"]),
            backend="onnxruntime",
            device=pose_device(cfg.get("pose_device", "auto")),
        )

    def __call__(self, frame: np.ndarray, persons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Blur every person's head in `frame` (BGR, in place).

        Returns keypoints (N, 17, 3) as [x, y, score] and head boxes (N, 4), NaN where a head box
        fell outside the image.
        """
        n = len(persons)
        kpts_out = np.full((n, NUM_KEYPOINTS, 3), np.nan)
        heads = np.full((n, 4), np.nan)
        if n == 0:
            return kpts_out, heads
        h, w = frame.shape[:2]
        kpts, scores = self.pose(frame, bboxes=persons.tolist())
        for i, (k, s, p) in enumerate(zip(kpts, scores, persons, strict=True)):
            kpts_out[i, :, :2], kpts_out[i, :, 2] = k, s
            box = clip_box(head_box(k, s, p, self.cfg)[0], w, h)
            if box is not None:
                blur_region(frame, box, self.cfg["blur"])
                heads[i] = box
        return kpts_out, heads
