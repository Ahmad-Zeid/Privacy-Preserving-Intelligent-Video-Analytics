"""Team 1 re-ID interface: list of (head-blurred) person crops -> (N, D) L2-normalised embeddings.

P3 implements it with OSNet, P4 with DINOv2; the tracker only calls `embed`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from perception.reid.osnet import build_osnet, load_pretrained

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(crops_bgr: list[np.ndarray], height: int, width: int) -> torch.Tensor:
    """BGR uint8 crops -> normalised float tensor (B, 3, H, W)."""
    batch = np.empty((len(crops_bgr), height, width, 3), dtype=np.float32)
    for i, c in enumerate(crops_bgr):
        rgb = cv2.cvtColor(
            cv2.resize(c, (width, height), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        batch[i] = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


class OSNetEmbedder:
    """OSNet features. `weights`: an ImageNet checkpoint (frozen baseline) or a MEVID fine-tune."""

    def __init__(
        self,
        weights: str | Path | None = None,
        name: str = "osnet_x1_0",
        image_size: tuple[int, int] = (256, 128),
        batch_size: int = 64,
        device: str | None = None,
        model: torch.nn.Module | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model = build_osnet(name)
            if weights is not None:
                load_pretrained(model, weights)
        self.model = model.to(self.device).eval()
        self.height, self.width = image_size
        self.batch_size = batch_size
        self.dim = self.model.feature_dim

    @torch.no_grad()
    def embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        feats = []
        for i in range(0, len(crops_bgr), self.batch_size):
            x = to_tensor(crops_bgr[i : i + self.batch_size], self.height, self.width)
            feats.append(self.model(x.to(self.device)).float().cpu())
        f = torch.cat(feats)
        return torch.nn.functional.normalize(f, dim=1).numpy()

    __call__ = embed
