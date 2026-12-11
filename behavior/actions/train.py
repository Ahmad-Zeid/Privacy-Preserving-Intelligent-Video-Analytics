"""Train and evaluate one keypoint action model (ST-GCN Pose or ST-GCN Pose + Object).

python -m behavior.actions.train --config configs/actions/stgcn_pose.yaml \
    --pose-dir $DATA_ROOT/poses/rtmpose-m --out-dir $DATA_ROOT/runs/stgcn-pose-s0 --seed 0 [--wandb]

Parameters are fitted on `train` only. The checkpoint is the epoch with the best `val` macro-F1.
`test` is scored only with --eval-test (eval_test=True): development runs never see test numbers;
the final, selected configuration is scored once. Writes to --out-dir:
  best.pt          checkpoint (state dict, classes, config, commit, seed, epoch)
  last.pt          end-of-epoch state (model, optimizer, scheduler, RNG and data-order state,
                   best so far, W&B run id). Rerunning with the same --out-dir resumes from it and
                   gives the same result as an uninterrupted run; a changed config or data
                   fingerprint refuses to resume
  train_log.jsonl  one line per epoch (train loss, val macro-F1), appended, never rewritten
  config.yaml      the exact config used
  metrics.json     reproducibility record + val/test metrics (macro-F1, accuracy, per-class
                   accuracy, support, confusion matrix, person-size breakdown)
  val_probs.npz / test_probs.npz   sample ids, evaluation window ends, probabilities, labels:
                   the input to fusion.py (test_probs only with --eval-test)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from behavior.actions import runlock
from behavior.actions.dataset import PoseClips, class_weights
from behavior.actions.metrics import by_group, confusion, macro_f1, per_class_accuracy, support
from behavior.actions.pose_extract import split_report
from behavior.actions.runlock import RunLock
from behavior.actions.stgcn import build_model


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    return {
        "commit": run("rev-parse", "--short", "HEAD") or "unknown",
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file, so an interruption never leaves a partial file that looks
    finished (metrics.json and study files mark a run as done)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dataset_record(ds: dict[str, PoseClips]) -> dict:
    """What data this run saw: a fingerprint of (sample id, split, label), the pose model and
    object source found in the files, sizes, and the split leakage report."""
    samples = [s for d in ds.values() for s in d.samples]
    key = "\n".join(sorted(f"{s.sample_id}|{s.split}|{s.label}" for s in samples))
    rows = [
        {
            "sample_id": s.sample_id,
            "video": s.video,
            "split": s.split,
            "frames": [round(float(s.times[0]), 3), round(float(s.times[-1]), 3)],
        }
        for s in samples
    ]
    return {
        "fingerprint": hashlib.sha256(key.encode()).hexdigest()[:16],
        "n": {k: len(d) for k, d in ds.items()},
        "dropped_low_pose": {k: d.dropped for k, d in ds.items()},
        "pose_models": sorted({s.pose_model for s in samples}),
        "object_sources": sorted({s.object_source for s in samples}),
        "split_leakage": split_report(rows),
    }


@torch.no_grad()
def predict_probs(model: nn.Module, ds: PoseClips, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    out = [
        torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        for x, _ in DataLoader(ds, batch_size=batch_size, shuffle=False)
    ]
    probs = np.concatenate(out) if out else np.zeros((0, len(ds.class_index)), np.float32)
    probs[ds.empty] = 1.0 / probs.shape[1]  # empty skeleton: no information (see PoseClips)
    return probs


def predictions(probs: np.ndarray, ds: PoseClips) -> np.ndarray:
    """Argmax, with -1 (abstain, always wrong) for empty skeleton sequences."""
    pred = probs.argmax(1)
    pred[ds.empty] = -1
    return pred


def evaluate(probs: np.ndarray, ds: PoseClips, classes: list[str]) -> dict:
    y, pred = ds.labels, predictions(probs, ds)
    return {
        "n": int(len(y)),
        "n_empty_abstained": int(ds.empty.sum()),
        "macro_f1": macro_f1(y, pred, len(classes)),
        "accuracy": float((y == pred).mean()) if len(y) else None,
        "per_class_accuracy": per_class_accuracy(y, pred, classes),
        "support": support(y, classes),
        "confusion_matrix": confusion(y, pred, len(classes)).tolist(),  # rows true, cols predicted
        "abstained_per_class": {
            c: int(((y == i) & (pred < 0)).sum()) for i, c in enumerate(classes)
        },
        "by_person_height": by_group(y, pred, ds.height_bins, classes),
    }


def save_probs(path: Path, ds: PoseClips, probs: np.ndarray, classes: list[str]) -> None:
    np.savez(
        path,
        sample_ids=np.array(ds.sample_ids),
        window_ends=ds.window_ends,
        probs=probs,
        labels=ds.labels,
        empty=ds.empty,
        classes=np.array(classes),
        height_bins=np.array(ds.height_bins),
    )


def rng_state(gen: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": gen.get_state(),
    }


def restore_rng(s: dict, gen: torch.Generator) -> None:
    """Generator states must be CPU ByteTensors, whatever device the checkpoint was loaded to.
    CUDA states are restored for the GPUs present (a run saved on 2 GPUs can resume on 1)."""
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"][: torch.cuda.device_count()]])
    gen.set_state(s["loader"].cpu())


def save_last(
    out_dir, model, opt, sched, gen, epoch, best_f1, best_epoch, seed, cfg, data_fp, wandb_id
) -> None:
    """End-of-epoch state, written to a temporary file and renamed, so an interruption while
    saving leaves the previous last.pt intact."""
    tmp = Path(out_dir) / "last.pt.tmp"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "rng": rng_state(gen),
            "epoch": epoch,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "seed": seed,
            "config": cfg,
            "data_fingerprint": data_fp,
            "wandb_id": wandb_id,
        },
        tmp,
    )
    tmp.replace(Path(out_dir) / "last.pt")


def resume_state(out_dir: Path, cfg: dict, seed: int, data_fp: str, device: str) -> dict | None:
    """last.pt of an interrupted run in `out_dir`, or None for a fresh run. Refuses to mix runs:
    the config, seed and data fingerprint must be the ones the checkpoint was trained with."""
    p = Path(out_dir) / "last.pt"
    if not p.exists():
        return None
    # loaded to CPU: RNG states must stay there; model and optimizer copy their tensors to the
    # parameters' device on load_state_dict (map_location="cuda" broke every GPU resume)
    s = torch.load(p, map_location="cpu", weights_only=False)
    for name, saved, now in (
        ("config", s["config"], cfg),
        ("seed", s["seed"], seed),
        ("data fingerprint", s["data_fingerprint"], data_fp),
    ):
        if saved != now:
            raise ValueError(f"{p} was trained with a different {name}; use a new --out-dir")
    return s


def train(
    config: str | Path,
    pose_dir: str | Path,
    out_dir: str | Path,
    seed: int = 0,
    use_wandb: bool = False,
    device: str | None = None,
    eval_test: bool = False,
) -> dict:
    """Train under a RunLock on `out_dir`: a second process writing the same run is refused."""
    with RunLock(out_dir):
        return _train(config, pose_dir, out_dir, seed, use_wandb, device, eval_test)


def _train(config, pose_dir, out_dir, seed, use_wandb, device, eval_test) -> dict:
    cfg = yaml.safe_load(Path(config).read_text())
    classes, dc, tc = cfg["classes"], cfg["data"], cfg["train"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    ds = {
        s: PoseClips(pose_dir, s, classes, dc, train=(s == "train"))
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
        generator=torch.Generator().manual_seed(seed),
    )

    model = build_model(cfg, len(classes)).to(device)
    weights = class_weights(ds["train"].labels, len(classes)) if tc["class_weighted_loss"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    record = {
        **git_state(),
        "seed": seed,
        "config_file": str(config),
        "config": cfg,
        "pose_dir": str(pose_dir),
        "data": dataset_record(ds),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": device,
        },
    }
    state = resume_state(out_dir, cfg, seed, record["data"]["fingerprint"], device)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    best_f1, best_epoch, start = -1.0, -1, 0
    if state:
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], loader.generator)
        best_f1, best_epoch, start = state["best_f1"], state["best_epoch"], state["epoch"] + 1
        print(f"resuming {out_dir} after epoch {state['epoch']} (best val macro-F1 {best_f1:.4f})")

    run = wandb = None
    if use_wandb:
        import wandb

        run = wandb.init(
            project="faceblind-va",
            name=f"{cfg['run_name']}-s{seed}",
            tags=["team-2", "actions", cfg["run_name"], "test-scored" if eval_test else "dev"],
            config=record,
            id=state["wandb_id"] if state and state.get("wandb_id") else None,
            resume="allow",
        )

    for epoch in range(start, tc["epochs"]):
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
        val_f1 = macro_f1(
            ds["val"].labels,
            predictions(predict_probs(model, ds["val"], device, tc["batch_size"]), ds["val"]),
            len(classes),
        )
        log = {"epoch": epoch, "train_loss": total / len(ds["train"]), "val_macro_f1": val_f1}
        runlock.check(out_dir)  # stop before writing if another process took the folder
        with open(out_dir / "train_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        if run:
            run.log(log)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg,
                    "commit": record["commit"],
                    "seed": seed,
                    "epoch": epoch,
                },
                out_dir / "best.pt.tmp",
            )
            (out_dir / "best.pt.tmp").replace(out_dir / "best.pt")  # never a half-written best.pt
        save_last(
            out_dir,
            model,
            opt,
            sched,
            loader.generator,
            epoch,
            best_f1,
            best_epoch,
            seed,
            cfg,
            record["data"]["fingerprint"],
            run.id if run else None,
        )

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["state_dict"])
    results = {**record, "best_epoch": best_epoch, "eval_test": eval_test, "test": None}
    for split in ("val", "test") if eval_test else ("val",):
        probs = predict_probs(model, ds[split], device, tc["batch_size"])
        save_probs(out_dir / f"{split}_probs.npz", ds[split], probs, classes)
        results[split] = evaluate(probs, ds[split], classes) if len(ds[split]) else None
    write_atomic(out_dir / "metrics.json", json.dumps(results, indent=2, default=str))
    if run:
        run.summary.update(
            {
                "test_macro_f1": (results["test"] or {}).get("macro_f1"),
                "val_macro_f1": best_f1,
                "best_epoch": best_epoch,
            }
        )
        art = wandb.Artifact(f"{cfg['run_name']}-s{seed}", type="model")
        for f in ("best.pt", "config.yaml", "metrics.json"):
            art.add_file(str(out_dir / f))
        run.log_artifact(art)
        run.finish()
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="configs/actions/stgcn_pose.yaml")
    p.add_argument("--pose-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--eval-test", action="store_true", help="score test (final runs only)")
    a = p.parse_args(argv)
    r = train(a.config, a.pose_dir, a.out_dir, a.seed, a.wandb, eval_test=a.eval_test)
    print(json.dumps({k: r[k] for k in ("commit", "best_epoch", "data")}, indent=2, default=str))
    for split in ("val", "test"):
        if r[split]:
            print(split, "macro-F1", round(r[split]["macro_f1"], 4), "n", r[split]["n"])


if __name__ == "__main__":
    main()
