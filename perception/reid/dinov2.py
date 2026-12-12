"""DINOv2 re-ID embedder (P4): list of head-blurred person crops -> (N, D) L2-normalised embeddings.

Same interface as `OSNetEmbedder` in `embedder.py`, so the scoring code and the tracker can use
either one. The embedding is DINOv2's CLS token: one summary vector per image (384 numbers, ViT-S).

Weights: Meta's official DINOv2 release via torch.hub (Apache 2.0). No extra pip dependency.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from perception.reid.embedder import to_tensor

PATCH = 14  # DINOv2 cuts images into 14x14-pixel patches: height and width must be multiples of 14
HUB_REPO = "facebookresearch/dinov2"


def load_dinov2(name: str = "dinov2_vits14") -> torch.nn.Module:
    """Download (first time only, then cached) and build a pretrained DINOv2 backbone."""
    return torch.hub.load(HUB_REPO, name)


def load_finetuned(
    weights: str | Path, name: str = "dinov2_vits14", backbone=None
) -> torch.nn.Module:
    """DINOv2 with the weights of a MEVID fine-tuning run (`model.pth` from `train_dinov2.py`).

    That file holds a `DINOv2ReID` state dict ("backbone.*" plus the training-only classifier). Only
    the backbone is kept: the tracker compares embeddings and never needs the 104-person classifier.
    `backbone`: an already built model to load into (tests use a fake one, no download).
    """
    state = torch.load(weights, map_location="cpu", weights_only=True)
    prefix = "backbone."
    kept = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    if not kept:
        raise ValueError(f"{weights} has no '{prefix}*' tensors: not a train_dinov2.py model.pth")
    model = backbone if backbone is not None else load_dinov2(name)
    model.load_state_dict(kept)  # strict: every backbone tensor must be there
    return model


def reid_weights(cfg: dict) -> str | None:
    """Fine-tuned re-ID weights to use: `weights` in the config, else FACEBLIND_REID_WEIGHTS."""
    return cfg.get("weights") or os.environ.get("FACEBLIND_REID_WEIGHTS") or None


def embedder_from_config(cfg: dict) -> DINOv2Embedder:
    """The tracker's re-ID model from `tracking.reid` in configs/perception.yaml: fine-tuned weights
    if `weights` (or the FACEBLIND_REID_WEIGHTS environment variable, as on the server) is set, else
    Meta's frozen ones."""
    size = tuple(cfg["image_size"])
    weights = reid_weights(cfg)
    if weights:
        return DINOv2Embedder(image_size=size, model=load_finetuned(weights, cfg["model"]))
    return DINOv2Embedder(name=cfg["model"], image_size=size)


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


class DINOv2ReID(torch.nn.Module):
    """DINOv2 set up for fine-tuning on MEVID, shaped like `OSNet` so P3's training loop can run it.

    Train mode: returns (logits, features); the training loop adds `classifier` (one output per
    training person). Eval mode: returns features only, so `OSNetEmbedder` / `DINOv2Embedder` and
    the scoring code use it unchanged.

    Only the last `train_last_blocks` of the ViT's blocks (12 for ViT-S) and the final norm are
    trained; the rest keeps Meta's weights. `param_groups` gives the new classifier a higher
    learning rate than the pretrained part.
    """

    def __init__(self, backbone: torch.nn.Module, train_last_blocks: int):
        super().__init__()
        if getattr(backbone, "chunked_blocks", False):
            raise ValueError("chunked DINOv2 blocks are not supported (torch.hub models are flat)")
        n = len(backbone.blocks)
        if not 0 <= train_last_blocks <= n:
            raise ValueError(f"train_last_blocks must be between 0 and {n}: {train_last_blocks}")
        self.backbone = backbone
        # both names: OSNetEmbedder reads feature_dim, DINOv2Embedder reads embed_dim
        self.feature_dim = self.embed_dim = backbone.embed_dim
        self.classifier = torch.nn.Identity()  # replaced by the training loop
        for p in backbone.parameters():
            p.requires_grad = False
        trained = list(backbone.blocks[n - train_last_blocks :]) if train_last_blocks else []
        if trained:
            trained.append(backbone.norm)  # the final norm sits after the last block
        for module in trained:
            for p in module.parameters():
                p.requires_grad = True

    def forward(self, x):
        v = self.backbone(x)  # CLS token after the final norm, (B, feature_dim)
        if not self.training:
            return v
        return self.classifier(v), v

    def param_groups(self, train_cfg: dict) -> list[dict]:
        """Pretrained blocks at `lr`, the new classifier at `lr x classifier_lr_mult`."""
        lr = train_cfg["lr"]
        backbone = [p for p in self.backbone.parameters() if p.requires_grad]
        head = list(self.classifier.parameters())
        groups = [{"params": head, "lr": lr * train_cfg["classifier_lr_mult"]}]
        if backbone:
            groups.append({"params": backbone, "lr": lr})
        return groups
