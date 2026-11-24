"""COCO-pretrained RF-DETR (no training): the detection baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}
SIZES |= {"base": "RFDETRBase", "large": "RFDETRLarge"}  # N-L only: XL/2XL are not Apache 2.0


class Detector:
    def __init__(self, cfg: dict[str, Any]):
        import rfdetr
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self.model = getattr(rfdetr, SIZES[cfg["model"]])()
        self.names = COCO_CLASSES
        self.threshold = cfg["threshold"]
        self.keep = set(cfg["classes"])

    def __call__(self, frame_rgb: np.ndarray):
        """Return sv.Detections for the kept classes, with data['cls'] holding class names."""
        det = self.model.predict(frame_rgb, threshold=self.threshold)
        names = np.array([self.names[c] for c in det.class_id], dtype=object)
        keep = np.isin(names, list(self.keep))
        det = det[keep]
        det.data["cls"] = names[keep]
        return det
