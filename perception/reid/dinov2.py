"""DINOv2 re-ID embedder (P4): list of head-blurred person crops -> (N, D) L2-normalised embeddings.

Same interface as `OSNetEmbedder` in `embedder.py`, so the scoring code and the tracker can use
either one. The embedding is DINOv2's CLS token: one summary vector per image (384 numbers, ViT-S).

Weights: Meta's official DINOv2 release via torch.hub (Apache 2.0). No extra pip dependency.
"""

from __future__ import annotations

import numpy as np
import torch

from perception.reid.embedder import to_tensor

PATCH = 14  # DINOv2 cuts images into 14x14-pixel patches: height and width must be multiples of 14
HUB_REPO = "facebookresearch/dinov2"


def load_dinov2(name: str = "dinov2_vits14") -> torch.nn.Module:
    """Download (first time only, then cached) and build a pretrained DINOv2 backbone."""
    return torch.hub.load(HUB_REPO, name)


class DINOv2Embedder:
    """DINOv2 features. Pass `model` to use an already built (e.g. fine-tuned or test) backbone."""

    def __init__(
        self,
        name: str = "dinov2_vits14",
        image_size: tuple[int, int] = (252, 126),
        batch_size: int = 64,
        device: str | None = None,
        model: torch.nn.Module | None = None,
    ):
        h, w = image_size
        if h % PATCH or w % PATCH:
            raise ValueError(f"image_size {image_size} must be multiples of {PATCH} for DINOv2")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (model if model is not None else load_dinov2(name)).to(self.device).eval()
        self.height, self.width = h, w
        self.batch_size = batch_size
        self.dim = self.model.embed_dim  # 384 for ViT-S/14

    @torch.no_grad()
    def embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        feats = []
        for i in range(0, len(crops_bgr), self.batch_size):
            x = to_tensor(crops_bgr[i : i + self.batch_size], self.height, self.width)
            # DINOv2's forward() returns the CLS token after the final norm: (B, embed_dim).
            feats.append(self.model(x.to(self.device)).float().cpu())
        f = torch.cat(feats)
        return torch.nn.functional.normalize(f, dim=1).numpy()

    __call__ = embed
