"""Fine-tune DINOv2 on MEVID and score it (P4). All settings come from a YAML config + seed.

    python -m perception.reid.train_dinov2 --config configs/reid/dinov2_vits14_mevid_blur.yaml \
        --data-root /content/mevid --out-dir $RUNS/dinov2-vits14-mevid-blur-s0

Same recipe as P3's OSNet runs on purpose: it calls `train_osnet.train` (same data, head blur,
P x K batches, softmax loss, warm-up + cosine schedule, checkpoint/resume, collapse check) and
`train_osnet.score`, so the CNN vs. transformer table compares models, not training recipes.
Only two things differ, both in the config: just the last `train_last_blocks` ViT blocks are
trained, and the new classifier learns `classifier_lr_mult` times faster than those blocks.

Writes to --out-dir: checkpoint.pth (resume after a Colab disconnect), model.pth, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from perception.reid.dinov2 import DINOv2Embedder, DINOv2ReID, load_dinov2
from perception.reid.mevid import load_mevid
from perception.reid.train_osnet import (
    CropReader,
    git_commit,
    limit_ids,
    score,
    seed_everything,
    train,
)


def run(
    config: Path,
    data_root: Path,
    out_dir: Path,
    seed: int,
    limit_train_ids: int | None = None,
    backbone: torch.nn.Module | None = None,
) -> dict:
    """`backbone` replaces the downloaded DINOv2 (tests use a tiny fake one)."""
    cfg = yaml.safe_load(config.read_text())
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    split = limit_ids(load_mevid(data_root), limit_train_ids, seed)
    reader = CropReader(cfg)
    if backbone is None:
        backbone = load_dinov2(cfg["model"]["name"])
    model = DINOv2ReID(backbone, cfg["train"]["train_last_blocks"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"training {n_train:,} of {n_all:,} backbone parameters", flush=True)

    history = []
    if cfg["train"]["epochs"] > 0:
        history = train(model, split, cfg, reader, device, out_dir / "checkpoint.pth")
        torch.save(model.state_dict(), out_dir / "model.pth")

    h, w = cfg["data"]["image_size"]
    embedder = DINOv2Embedder(image_size=(h, w), device=device, model=model)
    t0 = time.perf_counter()
    scores = score(embedder, split, cfg, reader)
    result = {
        "run_name": out_dir.name,
        "git_commit": git_commit(),
        "config_path": str(config),
        "config": cfg,
        "seed": seed,
        "dataset": {"name": "MEVID v1", "summary": split.summary()},
        "device": device,
        "trainable_params": n_train,
        "train_history": history,
        "eval_sec": round(time.perf_counter() - t0, 1),
        "scores": scores,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(scores, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="folder with MEVID files")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-train-ids", type=int, help="debug: train on this many identities only")
    a = p.parse_args(argv)
    run(a.config, a.data_root, a.out_dir, a.seed, a.limit_train_ids)


if __name__ == "__main__":
    main()
