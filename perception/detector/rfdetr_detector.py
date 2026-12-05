"""RF-DETR: COCO-pretrained (the baseline) or fine-tuned, when `weights` points to a checkpoint."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}
SIZES |= {"base": "RFDETRBase", "large": "RFDETRLarge"}  # N-L only: XL/2XL are not Apache 2.0


class Detector:
    def __init__(self, cfg: dict[str, Any]):
        import rfdetr

        model = getattr(rfdetr, SIZES[cfg["model"]])
        # A fine-tuned checkpoint (.pth) from perception/detector/train.py; the server sets it with
        # FACEBLIND_DETECTOR_WEIGHTS. None: the COCO-pretrained weights.
        weights = cfg.get("weights") or os.environ.get("FACEBLIND_DETECTOR_WEIGHTS")
        self.model = model.from_checkpoint(weights) if weights else model()
        self.threshold = cfg["threshold"]
        self.keep = set(cfg["classes"])

    def __call__(self, frame_rgb: np.ndarray):
        """Return sv.Detections for the kept classes, with data['cls'] holding class names."""
        det = self.model.predict(frame_rgb, threshold=self.threshold)
        names = np.asarray(det.data["class_name"], dtype=object)  # the model's own class names
        keep = np.isin(names, list(self.keep))
        det = det[keep]
        det.data["cls"] = names[keep]
        return det
