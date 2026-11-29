"""Train and evaluate the keypoint-only action model.

python -m behavior.actions.train --config configs/actions/stgcn.yaml --pose-dir $DATA_ROOT/poses \
    --out-dir $DATA_ROOT/runs/stgcn --seed 0 [--wandb]

Keeps the epoch with the best validation macro-F1, then reports on test: macro-F1, per-class
accuracy and accuracy by person height. Writes best.pt (checkpoint), metrics.json and
test_probs.npz / val_probs.npz (sample ids + probabilities, the input to fusion.py).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from behavior.actions.dataset import PoseClips, class_weights
from behavior.actions.metrics import accuracy_by_group, macro_f1, per_class_accuracy
from behavior.actions.stgcn import build_model


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_probs(model: nn.Module, ds: PoseClips, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in DataLoader(ds, batch_size=batch_size, shuffle=False):
        out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def evaluate(probs: np.ndarray, ds: PoseClips, classes: list[str]) -> dict:
    y, pred = ds.labels, probs.argmax(1)
    return {
        "macro_f1": macro_f1(y, pred, len(classes)),
        "accuracy": float((y == pred).mean()) if len(y) else 0.0,
        "per_class_accuracy": per_class_accuracy(y, pred, classes),
        "by_person_height": accuracy_by_group(y, pred, ds.height_bins),
        "n": len(y),
    }


def save_probs(path: Path, ds: PoseClips, probs: np.ndarray, classes: list[str]) -> None:
    np.savez(
        path,
        sample_ids=np.array(ds.sample_ids),
        probs=probs,
        labels=ds.labels,
        classes=np.array(classes),
        height_bins=np.array(ds.height_bins),
    )


def train(
    config: str | Path,
    pose_dir: str | Path,
    out_dir: str | Path,
    seed: int = 0,
    use_wandb: bool = False,
    device: str | None = None,
) -> dict:
    cfg = yaml.safe_load(Path(config).read_text())
    classes, dc, tc = cfg["classes"], cfg["data"], cfg["train"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    ds = {
        s: PoseClips(pose_dir, s, classes, dc, train=(s == "train"), seed=seed)
        for s in ("train", "val", "test")
    }
    if len(ds["train"]) == 0 or len(ds["val"]) == 0:
        raise ValueError(f"no train/val samples in {pose_dir} for classes {classes}")
    loader = DataLoader(
        ds["train"],
        batch_size=tc["batch_size"],
        shuffle=True,
        num_workers=tc["num_workers"],
        drop_last=len(ds["train"]) > tc["batch_size"],
    )

    model = build_model(cfg["model"], len(classes)).to(device)
    weights = class_weights(ds["train"].labels, len(classes)) if tc["class_weighted_loss"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    run = wandb = None
    meta = {
        "commit": git_commit(),
        "seed": seed,
        "config": cfg,
        "pose_dir": str(pose_dir),
        "n": {s: len(d) for s, d in ds.items()},
    }
    if use_wandb:
        import wandb

        run = wandb.init(
            project="faceblind-va",
            name=f"{cfg['run_name']}-s{seed}",
            tags=["team-2", "actions", "keypoint"],
            config=meta,
        )

    best_f1, best_epoch = -1.0, -1
    for epoch in range(tc["epochs"]):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()
        val = evaluate(
            predict_probs(model, ds["val"], device, tc["batch_size"]), ds["val"], classes
        )
        log = {
            "epoch": epoch,
            "train_loss": total / len(ds["train"]),
            "val_macro_f1": val["macro_f1"],
        }
        if run:
            run.log(log)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg,
                    "commit": meta["commit"],
                    "seed": seed,
                    "epoch": epoch,
                },
                out_dir / "best.pt",
            )

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    results = {**meta, "best_epoch": best_epoch}
    for split in ("val", "test"):
        probs = predict_probs(model, ds[split], device, tc["batch_size"])
        save_probs(out_dir / f"{split}_probs.npz", ds[split], probs, classes)
        results[split] = evaluate(probs, ds[split], classes) if len(ds[split]) else None
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    if run:
        run.summary.update(
            {
                "test_macro_f1": (results["test"] or {}).get("macro_f1"),
                "val_macro_f1": best_f1,
                "best_epoch": best_epoch,
            }
        )
        art = wandb.Artifact(f"{cfg['run_name']}-s{seed}", type="model")
        art.add_file(str(out_dir / "best.pt"))
        run.log_artifact(art)
        run.finish()
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/actions/stgcn.yaml"))
    p.add_argument("--pose-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args(argv)
    r = train(a.config, a.pose_dir, a.out_dir, a.seed, a.wandb)
    print(json.dumps({k: r[k] for k in ("best_epoch", "val", "test")}, indent=2, default=str))


if __name__ == "__main__":
    main()
