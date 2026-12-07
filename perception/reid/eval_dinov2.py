"""Score a frozen (not fine-tuned) DINOv2 on the MEVID test set (P4). Settings from a YAML config.

    python -m perception.reid.eval_dinov2 --config configs/reid/dinov2_vits14_frozen.yaml \
        --data-root /content/mevid --out-dir /content/drive/MyDrive/faceblind-va/runs/dinov2-s0

Uses P3's MEVID loader, crop head blur and scoring (`train_osnet.score`), so the numbers sit in the
same table as OSNet's. Only needs MEVID's test images. Writes metrics.json to --out-dir in the same
format as train_osnet (git commit, config, seed, dataset summary, scores per mode).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from perception.reid.dinov2 import DINOv2Embedder
from perception.reid.mevid import load_mevid
from perception.reid.train_osnet import CropReader, git_commit, score, seed_everything


def run(
    config: Path,
    data_root: Path,
    out_dir: Path,
    seed: int,
    model: torch.nn.Module | None = None,
) -> dict:
    """`model` replaces the downloaded DINOv2 (tests use a tiny fake one)."""
    cfg = yaml.safe_load(config.read_text())
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    split = load_mevid(data_root)
    h, w = cfg["data"]["image_size"]
    embedder = DINOv2Embedder(
        name=cfg["model"]["name"],
        image_size=(h, w),
        batch_size=cfg["data"]["batch_size"],
        device=device,
        model=model,
    )
    t0 = time.perf_counter()
    scores = score(embedder, split, cfg, CropReader(cfg))
    result = {
        "run_name": out_dir.name,
        "git_commit": git_commit(),
        "config_path": str(config),
        "config": cfg,
        "seed": seed,
        "dataset": {"name": "MEVID v1", "summary": split.summary()},
        "device": device,
        "train_history": [],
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
    a = p.parse_args(argv)
    run(a.config, a.data_root, a.out_dir, a.seed)


if __name__ == "__main__":
    main()
