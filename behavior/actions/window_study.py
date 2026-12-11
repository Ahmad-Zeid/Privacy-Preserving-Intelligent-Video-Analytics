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
  pad_full        deployment proxy: every empty grid point gets the nearest posed frame (the
                  person held still before and after the activity), so every window is full, as
                  on a continuous track, and the motion is unchanged. No model is trained on it.
                  Static padding is a stand-in for real context (walking, standing), not a copy.

Diagnostics reported next to the scores (none is causal proof on its own):
  - count-only baseline: what the count alone gives at this window length;
  - count-rule agreement: share of predictions equal to the count-only rule's prediction for the
    same window. If it rises under central_k, predictions follow the count;
  - reference: the k-point model on its own windows sees the same posed frames as central_k gives
    a longer-window model, but was trained on them (the retraining control of ROAR, Hooker et al.
    2019). A longer-window model far below it under central_k reacts to the shift, not to lost
    information.

Also per model: scores on the val windows that are really full in MEVA (only long classes have
them), and per person-size bin for every condition.

Training variants (temporal thinning, thinning.py) are trained and scored exactly like the
baselines; only `data.augment.thinning` differs. Results are written to `study_v2.json` in each
run folder; the first study's `window_study.json` files are kept as they are.

Empty windows (no posed point) are abstentions everywhere (`train.predictions`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from behavior.actions.dataset import PoseClips
from behavior.actions.metrics import (
    by_group,
    confusion,
    count_only_baseline,
    macro_f1,
    per_class_accuracy,
)
from behavior.actions.runlock import RunLock
from behavior.actions.thinning import posed_mask
from behavior.actions.windows import PoseWindow, encode

CONDITIONS = ("original", "central_k", "freeze", "pad_full")
STUDY_FILE = "study_v2.json"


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
    elif mode == "pad_full":
        near = posed[np.argmin(np.abs(np.arange(t)[:, None] - posed[None, :]), axis=1)]
        kp, pb, ob = w.kpts[near].copy(), w.person_boxes[near].copy(), w.object_boxes[near].copy()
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
            "by_person_height": by_group(y, pred, val.height_bins, classes),
        }
        if mode == "original":
            full = np.array([w.pose_frames() for _, w in val.eval_windows]) == val.cfg["frames"]
            out["real_full_windows"] = {
                "n": int(full.sum()),
                "per_class_accuracy": per_class_accuracy(y[full], pred[full], classes),
                "support": {c: int((y[full] == i).sum()) for i, c in enumerate(classes)},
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
                    _study_run(
                        base,
                        run,
                        frames,
                        seed,
                        pose_dir,
                        probe_points,
                        use_wandb,
                        device,
                        study_file="window_study.json",
                    )
            results.setdefault(frames, {})[seed] = json.loads(done.read_text())
    (root / "window_study.json").write_text(json.dumps(results, indent=2))
    return results


def run_name(frames: int, variant: str, seed: int) -> str:
    """Run folder: baselines keep the first study's names (W32-s0), variants add theirs."""
    return f"W{frames}-s{seed}" if variant == "base" else f"W{frames}-{variant}-s{seed}"


def run_thinning_study(
    base_config: str,
    pose_dir: str,
    out_root: str,
    plan: dict[str, dict],
    seeds=(0, 1, 2),
    probe_points: int = 8,
    use_wandb: bool = False,
    device: str | None = None,
) -> list[dict]:
    """Baselines and thinning variants, trained and studied identically (val only).

    `plan`: variant name -> {"sizes": [...], "thinning": None | thinning config}; "base" is the
    baseline (no thinning). Runs go seed by seed, so every seed's comparison is complete before
    the next starts. Finished trainings are reused (the first study's W*-s0 baselines included:
    their config must equal the one rebuilt here), and finished studies are read back. Writes
    <run>/study_v2.json per run and <out_root>/study_v2.json with every record. Never touches
    test."""
    import json
    from pathlib import Path

    import yaml

    base = yaml.safe_load(Path(base_config).read_text())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(out_root)
    records = []
    for seed in seeds:
        for variant, spec in plan.items():
            for frames in spec["sizes"]:
                run = root / run_name(frames, variant, seed)
                done = run / STUDY_FILE
                if not done.exists():
                    with RunLock(run):
                        _study_run(
                            base,
                            run,
                            frames,
                            seed,
                            pose_dir,
                            probe_points,
                            use_wandb,
                            device,
                            thinning=spec.get("thinning"),
                            study_file=STUDY_FILE,
                        )
                r = json.loads(done.read_text())
                records.append({"frames": frames, "variant": variant, "seed": seed, "study": r})
    from behavior.actions.train import write_atomic

    write_atomic(root / STUDY_FILE, json.dumps(records, indent=2))
    return records


_DATA: dict = {}


def _study_data(pose_dir, frames, classes, dc) -> tuple[PoseClips, PoseClips]:
    """Train and val datasets for scoring, built once per (pose_dir, window length)."""
    key = (str(pose_dir), frames)
    if key not in _DATA:
        _DATA.clear()  # one window length at a time in memory
        _DATA[key] = (
            PoseClips(pose_dir, "train", classes, dc, train=True),
            PoseClips(pose_dir, "val", classes, dc),
        )
    return _DATA[key]


def study_config(base: dict, frames: int, thinning: dict | None = None) -> dict:
    cfg = yaml_copy(base)
    cfg["data"]["frames"] = frames
    cfg["inference"]["min_pose_frames"] = min(cfg["inference"]["min_pose_frames"], frames)
    if thinning:
        cfg["data"]["augment"]["thinning"] = dict(thinning)
    return cfg


def yaml_copy(d: dict) -> dict:
    import yaml

    return yaml.safe_load(yaml.safe_dump(d))


def _study_run(
    base,
    run,
    frames,
    seed,
    pose_dir,
    probe_points,
    use_wandb,
    device,
    thinning: dict | None = None,
    study_file: str = "window_study.json",
) -> None:
    import json

    import yaml

    from behavior.actions.stgcn import build_model
    from behavior.actions.train import git_state, train, write_atomic

    if (run / study_file).exists():  # finished by the previous holder
        return
    cfg = study_config(base, frames, thinning)
    run.mkdir(parents=True, exist_ok=True)
    cfg_path = run / "study_config.yaml"
    if cfg_path.exists() and (run / "metrics.json").exists():
        old = yaml.safe_load(cfg_path.read_text())
        if old != cfg:  # a finished run is reused only if it was trained with this exact config
            raise ValueError(f"{run}: trained with a different config than this study's")
    else:
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if not (run / "metrics.json").exists():
        train(cfg_path, pose_dir, run, seed=seed, use_wandb=use_wandb, device=device)
    classes, dc = cfg["classes"], cfg["data"]
    model = build_model(cfg, len(classes)).to(device)
    ck = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    tr, va = _study_data(pose_dir, frames, classes, dc)
    r = study(model, tr, va, classes, device, cfg["train"]["batch_size"], probe_points)
    r.update(
        seed=seed,
        best_epoch=ck["epoch"],
        commit=ck.get("commit"),
        study_commit=git_state().get("commit"),
        thinning=thinning,
    )
    write_atomic(run / study_file, json.dumps(r, indent=2))


# ------------------------------------------------------------------ tables across seeds

PRIMARY, TIEBREAK = "original", "pad_full"


def study_rows(records: list[dict]) -> list[dict]:
    """One flat row per (window, variant, seed, condition), with per-class accuracy and macro-F1
    per person-size bin."""
    rows = []
    for rec in records:
        r = rec["study"]
        for mode, c in r["conditions"].items():
            row = _row(rec["frames"], rec["seed"], mode, r, c)
            row["variant"] = rec["variant"]
            for g, v in c.get("by_person_height", {}).items():
                row[f"f1_h{g}"] = v["macro_f1"]
            rows.append(row)
    return rows


def _sort_key(k: tuple) -> tuple:
    """Numbers numerically (8 before 16), strings alphabetically."""
    return tuple((0, x, "") if isinstance(x, int | float) else (1, 0, str(x)) for x in k)


def mean_sd(values) -> tuple[float, float, int]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"), len(v)


def aggregate(rows: list[dict], value: str, keys=("frames", "variant", "condition")) -> list[dict]:
    """Mean and sample SD of `value` over seeds, per `keys`."""
    by: dict = {}
    for r in rows:
        by.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    out = []
    for k, vals in sorted(by.items(), key=lambda kv: _sort_key(kv[0])):
        m, sd, n = mean_sd(vals)
        out.append({**dict(zip(keys, k, strict=True)), "mean": m, "sd": sd, "n_seeds": n})
    return out


def paired_deltas(rows: list[dict], value: str = "macro_f1") -> list[dict]:
    """Variant minus baseline, same window, condition and seed (same initialisation and batch
    order: thinning draws from the per-sample numpy generator, not from torch's), then mean and SD
    over seeds."""
    base = {
        (r["frames"], r["condition"], r["seed"]): r[value] for r in rows if r["variant"] == "base"
    }
    d: dict = {}
    for r in rows:
        k = (r["frames"], r["condition"], r["seed"])
        if r["variant"] != "base" and k in base:
            d.setdefault((r["frames"], r["variant"], r["condition"]), []).append(r[value] - base[k])
    out = []
    for (f, v, c), vals in sorted(d.items(), key=lambda kv: _sort_key(kv[0])):
        m, sd, n = mean_sd(vals)
        out.append(
            {
                "frames": f,
                "variant": v,
                "condition": c,
                "delta_mean": m,
                "delta_sd": sd,
                "n_seeds": n,
            }
        )
    return out


def within_one_se(items: list[dict]) -> list[dict]:
    """Items whose `mean` is within one standard error (sd / sqrt(n_seeds)) of the best one's:
    the one-standard-error rule (Breiman et al. 1984; Hastie et al. 2009, sec. 7.10)."""
    best = max(items, key=lambda a: a["mean"])
    se = np.nan_to_num(best["sd"]) / np.sqrt(max(best["n_seeds"], 1))
    return [a for a in items if best["mean"] - a["mean"] <= se + 1e-12]


def contenders(rows: list[dict], k_se: float = 2.0) -> dict:
    """After the screening seeds (exploratory; design doc D-W5 needs 3 seeds to select): the
    configurations that get the remaining seeds. Uses the primary condition. With few seeds a
    per-configuration SD is unreliable, so the SD is pooled over configurations (mean variance)
    and a configuration is dropped only if the best mean exceeds its own by more than
    k_se * pooled_sd * sqrt(2 / n_seeds), the standard error of a difference of two means. With
    no SD estimate (one seed) nothing is dropped."""
    agg = [a for a in aggregate(rows, "macro_f1") if a["condition"] == PRIMARY]
    best = max(agg, key=lambda a: a["mean"])
    var = [a["sd"] ** 2 for a in agg if np.isfinite(a["sd"])]
    n = min(a["n_seeds"] for a in agg)
    pooled = float(np.sqrt(np.mean(var))) if var else float("nan")
    margin = k_se * pooled * np.sqrt(2 / n) if np.isfinite(pooled) else float("inf")
    keep = [a for a in agg if best["mean"] - a["mean"] <= margin + 1e-12]
    strip = ("frames", "variant", "mean", "sd", "n_seeds")
    return {
        "exploratory": True,
        "n_seeds": n,
        "pooled_sd": pooled,
        "k_se": k_se,
        "margin": margin,
        "keep": [{k: a[k] for k in strip} for a in keep],
        "dropped": [{k: a[k] for k in strip} for a in agg if a not in keep],
    }


def restrict_plan(plan: dict[str, dict], keep: list[dict]) -> dict[str, dict]:
    """`plan` with only the (frames, variant) pairs listed in `keep`."""
    pairs = {(k["frames"], k["variant"]) for k in keep}
    out = {}
    for v, spec in plan.items():
        sizes = [f for f in spec["sizes"] if (f, v) in pairs]
        if sizes:
            out[v] = {**spec, "sizes": sizes}
    return out


def select_config(rows: list[dict], min_seeds: int = 3) -> dict:
    """The window choice (design doc D-W5), from study rows over seeds:

    1. realistic performance decides: mean val macro-F1 on the original windows; every
       configuration within one standard error of the best is kept (one-SE rule);
    2. only among those, the full-window deployment proxy (`pad_full`) breaks the tie, again with
       the one-SE rule, so a diagnostic probe never outweighs a real performance difference;
    3. remaining ties go to the simpler configuration: shorter window, then no thinning.
    Configurations with fewer than `min_seeds` seeds are not eligible."""
    agg = [a for a in aggregate(rows, "macro_f1") if a["n_seeds"] >= min_seeds]
    prim = [a for a in agg if a["condition"] == PRIMARY]
    if not prim:
        raise ValueError(f"no configuration has {min_seeds} seeds yet")
    step1 = within_one_se(prim)
    keys = {(a["frames"], a["variant"]) for a in step1}
    tb = [a for a in agg if a["condition"] == TIEBREAK and (a["frames"], a["variant"]) in keys]
    step2 = within_one_se(tb) if tb else step1
    pick = min(step2, key=lambda a: (a["frames"], a["variant"] != "base"))
    strip = ("frames", "variant", "mean", "sd", "n_seeds")
    return {
        "best_original": {k: max(prim, key=lambda a: a["mean"])[k] for k in strip},
        "within_one_se_original": [{k: a[k] for k in strip} for a in step1],
        "within_one_se_pad_full": [{k: a[k] for k in strip} for a in step2],
        "selected": {"frames": pick["frames"], "variant": pick["variant"]},
    }
