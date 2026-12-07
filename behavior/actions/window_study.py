"""Window-length study (val only): does a model use the posed-point count instead of motion?

MEVA boxes a person only during the activity, so in a fixed window the number of posed grid
points tracks the activity's duration and, through it, the class (docs/results/p1.0 §5-6).
For each trained model (one per window length, identical training otherwise) this module scores
the val windows under three conditions, all built from the same posed frames:

  original        the evaluation window as trained
  central_k       count-equalised probe: only the k posed points nearest the window centre are
                  kept (the rest are emptied, as MEVA leaves them). Removes the count cue AND the
                  motion outside the centre, so a drop alone is not proof of count reliance.
  freeze          control: every posed point is replaced by the central posed frame. Keeps the
                  count, removes all motion. A model that keeps much of its score here is using
                  the count (and static posture) rather than motion.

Diagnostics reported next to the scores (none is causal proof on its own):
  - count-only baseline: what the count alone gives at this window length;
  - count-rule agreement: share of predictions equal to the count-only rule's prediction for the
    same window. If it rises under central_k, predictions follow the count;
  - reference: the k-point model on its own windows sees the same posed frames as central_k gives
    a longer-window model, but was trained on them (the retraining control of ROAR, Hooker et al.
    2019). A longer-window model far below it under central_k reacts to the shift, not to lost
    information.

Empty windows (no posed point) are abstentions everywhere (`train.predictions`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from behavior.actions.dataset import PoseClips
from behavior.actions.metrics import confusion, count_only_baseline, macro_f1, per_class_accuracy
from behavior.actions.runlock import RunLock
from behavior.actions.windows import PoseWindow, encode

CONDITIONS = ("original", "central_k", "freeze")


def posed_mask(w: PoseWindow) -> np.ndarray:
    return np.isfinite(w.kpts[:, :, 0]).all(axis=1)


def intervene(w: PoseWindow, mode: str, k: int = 8) -> PoseWindow:
    """A copy of `w` under one of CONDITIONS (see the module docstring). Unposed points stay
    empty; emptied points lose their person box too, exactly as unboxed MEVA frames."""
    if mode == "original":
        return w
    posed = np.flatnonzero(posed_mask(w))
    if len(posed) == 0:
        return w
    t = len(w.kpts)
    centre = posed[np.argmin(np.abs(posed - (t - 1) / 2))]
    kp, pb, ob = w.kpts.copy(), w.person_boxes.copy(), w.object_boxes.copy()
    if mode == "central_k":
        keep = posed[np.argsort(np.abs(posed - (t - 1) / 2), kind="stable")[:k]]
        drop = np.setdiff1d(posed, keep)
        kp[drop], pb[drop], ob[drop] = np.nan, np.nan, np.nan
    elif mode == "freeze":
        kp[posed], pb[posed], ob[posed] = (
            w.kpts[centre],
            w.person_boxes[centre],
            w.object_boxes[centre],
        )
    else:
        raise ValueError(f"unknown condition {mode!r}")
    return replace(w, kpts=kp, person_boxes=pb, object_boxes=ob)


class Intervened(Dataset):
    """The evaluation windows of `ds` under one condition, encoded as in training."""

    def __init__(self, ds: PoseClips, mode: str, k: int):
        self.ds = ds
        self.windows = [intervene(w, mode, k) for _, w in ds.eval_windows]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        dc = self.ds.cfg
        x = encode(self.windows[i], dc["min_keypoint_conf"], dc["object_nodes"])
        return torch.from_numpy(x), int(self.ds.labels[i])


@torch.no_grad()
def _predict(model, data: Dataset, empty: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    out = [
        model(x.to(device)).argmax(1).cpu().numpy()
        for x, _ in DataLoader(data, batch_size=batch_size, shuffle=False)
    ]
    pred = np.concatenate(out) if out else np.zeros(0, int)
    pred[empty] = -1  # abstain
    return pred


def count_rule(train: PoseClips, counts_eval: np.ndarray) -> np.ndarray:
    """The count-only rule (most frequent train label per posed count) applied to `counts_eval`."""
    tr_counts = [w.pose_frames() for _, w in train.eval_windows]
    by = {}
    for n, y in zip(tr_counts, train.labels, strict=True):
        by.setdefault(n, Counter())[int(y)] += 1
    overall = Counter(train.labels.tolist()).most_common(1)[0][0]
    rule = {n: c.most_common(1)[0][0] for n, c in by.items()}
    return np.array([rule.get(int(n), overall) for n in counts_eval])


def scores(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    k = len(classes)
    return {
        "macro_f1": macro_f1(y, pred, k),
        "accuracy": float((y == pred).mean()) if len(y) else None,
        "per_class_accuracy": per_class_accuracy(y, pred, classes),
        "confusion_matrix": confusion(y, pred, k).tolist(),  # rows true, cols predicted
        "abstained_per_class": {
            c: int(((y == i) & (pred < 0)).sum()) for i, c in enumerate(classes)
        },
    }


def coverage(ds: PoseClips, classes: list[str]) -> dict:
    """Per class: mean share of the window's points that are posed, and windows with all posed."""
    t = ds.cfg["frames"]
    n = np.array([w.pose_frames() for _, w in ds.eval_windows])
    return {
        c: {
            "posed_share": float(n[ds.labels == i].mean() / t) if (ds.labels == i).any() else None,
            "full_share": float((n[ds.labels == i] == t).mean())
            if (ds.labels == i).any()
            else None,
        }
        for i, c in enumerate(classes)
    }


def study(
    model, train: PoseClips, val: PoseClips, classes: list[str], device: str, batch_size: int, k=8
) -> dict:
    """All conditions and diagnostics for one trained model on val (see module docstring)."""
    y = val.labels
    tr_counts = [w.pose_frames() for _, w in train.eval_windows]
    out = {
        "frames": val.cfg["frames"],
        "probe_points": k,
        "n_val": int(len(y)),
        "count_only_val_macro_f1": count_only_baseline(
            tr_counts,
            train.labels.tolist(),
            [w.pose_frames() for _, w in val.eval_windows],
            y.tolist(),
        ),
        "coverage": coverage(val, classes),
        "train_dropped": train.dropped,
        "conditions": {},
    }
    for mode in CONDITIONS:
        data = Intervened(val, mode, k)
        pred = _predict(model, data, val.empty, device, batch_size)
        counts = np.array([w.pose_frames() for w in data.windows])
        rule = count_rule(train, counts)
        out["conditions"][mode] = {
            **scores(y, pred, classes),
            "count_rule_agreement": float((pred == rule).mean()) if len(y) else None,
            "count_rule_val_macro_f1": macro_f1(y, rule, len(classes)),
        }
    return out


def summary_rows(results: dict[int, dict[int, dict]]) -> list[dict]:
    """One flat row per (window length, seed, condition) for a table."""
    rows = []
    for frames, by_seed in sorted(results.items()):
        for seed, r in sorted(by_seed.items()):
            for mode, c in r["conditions"].items():
                rows.append(_row(frames, seed, mode, r, c))
    return rows


def _row(frames, seed, mode, r, c) -> dict:
    return {
        "frames": frames,
        "seed": seed,
        "condition": mode,
        "macro_f1": round(c["macro_f1"], 4),
        "count_only_f1": round(r["count_only_val_macro_f1"], 4),
        "count_rule_agreement": round(c["count_rule_agreement"], 4),
        "abstained": sum(c["abstained_per_class"].values()),
        **{f"acc_{k}": v for k, v in c["per_class_accuracy"].items()},
    }


def run_study(
    base_config: str,
    pose_dir: str,
    out_root: str,
    sizes=(8, 16, 32),
    seeds=(0,),
    probe_points: int = 8,
    use_wandb: bool = False,
    device: str | None = None,
) -> dict:
    """Train one model per (window length, seed) with everything else identical (config, seed,
    samples, epochs, optimiser), then `study` each on val. Resumable: finished training runs are
    reused (train.py resumes from last.pt; a finished run is not retrained), and finished
    studies are read back. Writes <out_root>/W<frames>-s<seed>/{config.yaml, metrics.json, ...,
    window_study.json} and <out_root>/window_study.json. Never touches test."""
    import json
    from pathlib import Path

    import yaml

    base = yaml.safe_load(Path(base_config).read_text())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(out_root)
    results: dict[int, dict] = {}
    for seed in seeds:
        for frames in sizes:
            run = root / f"W{frames}-s{seed}"
            done = run / "window_study.json"
            if not done.exists():
                with RunLock(run):  # one writer per run folder (see runlock.py)
                    _study_run(base, run, frames, seed, pose_dir, probe_points, use_wandb, device)
            results.setdefault(frames, {})[seed] = json.loads(done.read_text())
    (root / "window_study.json").write_text(json.dumps(results, indent=2))
    return results


def _study_run(base, run, frames, seed, pose_dir, probe_points, use_wandb, device) -> None:
    import json

    import yaml

    from behavior.actions.stgcn import build_model
    from behavior.actions.train import train

    if (run / "window_study.json").exists():  # finished by the previous holder
        return
    cfg = yaml.safe_load(yaml.safe_dump(base))
    cfg["data"]["frames"] = frames
    cfg["inference"]["min_pose_frames"] = min(cfg["inference"]["min_pose_frames"], frames)
    run.mkdir(parents=True, exist_ok=True)
    cfg_path = run / "study_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if not (run / "metrics.json").exists():
        train(cfg_path, pose_dir, run, seed=seed, use_wandb=use_wandb, device=device)
    classes, dc = cfg["classes"], cfg["data"]
    model = build_model(cfg, len(classes)).to(device)
    ck = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    tr = PoseClips(pose_dir, "train", classes, dc, train=True)
    va = PoseClips(pose_dir, "val", classes, dc)
    r = study(model, tr, va, classes, device, cfg["train"]["batch_size"], probe_points)
    r.update(seed=seed, best_epoch=ck["epoch"], commit=ck.get("commit"))
    (run / "window_study.json").write_text(json.dumps(r, indent=2))
