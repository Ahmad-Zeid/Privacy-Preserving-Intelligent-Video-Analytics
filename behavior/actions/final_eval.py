"""P1's one test evaluation of the frozen keypoint model (configs/actions/p1_final.yaml).

Nothing is trained or tuned here. The three seed checkpoints that D-W5 selected on val are
re-scored on val first (they must reproduce the study's val_probs.npz, so the files are the ones
that were selected), then scored once on test. Test poses and test scores are refused until the
team accepts decision 0010 (`require_accepted`).

Reported per seed and as mean ± SD over the seeds: macro-F1, accuracy, per class, per person-height
bin, per site, without the hand-picked event clips, and a clip-level bootstrap interval (windows of
one clip are not independent). With P2's run folders (`p2_runs`: MViTv2-S, Qwen3-VL), each model is
reported on the same matched test windows and fused with the keypoint model, the weight chosen on
val per seed (`run_fusion`, from the saved keypoint probabilities, so test is scored once).
`check_p2_val` checks P2's val files against ours before any test is read.
Driver: notebooks/team2/hz-final-eval.ipynb (sequences test-poses and final-eval).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from behavior.actions.metrics import by_group, macro_f1, per_class_accuracy

STATUS = re.compile(r"\*\*Status:\*\*\s*([A-Za-z]+)")


def decision_status(path: str | Path) -> str:
    m = STATUS.search(Path(path).read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"{path}: no '**Status:**' line")
    return m.group(1)


def require_accepted(path: str | Path) -> None:
    status = decision_status(path)
    if status != "Accepted":
        raise PermissionError(
            f"{path} is '{status}': test poses and test scores wait until the team accepts it"
        )


def require_frozen(cfg: dict) -> None:
    """Decision 0010 rule 1: model, window, fusion weight and thresholds are chosen on val and
    committed before test poses are extracted or test is scored. The model, window and thresholds
    are in this config and its model config; the fusion weight is `frozen_fusion_weights`, one per
    keypoint seed, copied from `check_p2_val` (val only) into p1_final.yaml and committed."""
    require_accepted(cfg["decision"])
    name = cfg["fuse_with"]
    w = (cfg.get("frozen_fusion_weights") or {}).get(name) or {}
    missing = [r for r in cfg["selected"]["runs"] if not isinstance(w.get(r), int | float)]
    if missing:
        raise PermissionError(
            f"decision rule 1: the fusion weight with {name} is not frozen for {missing}. Run the "
            "val check (SEQUENCE fusion), copy its weights into frozen_fusion_weights in "
            "configs/actions/p1_final.yaml and commit, before any test pose or test score"
        )


def clip_of(video: str) -> str:
    """meva/<clip>.r13.avi -> <clip> (the clip_id of data/splits)."""
    return re.sub(r"\.r\d+\.avi$", "", Path(video).name)


def site_of(clip: str) -> str:
    parts = clip.split(".")
    return parts[-2] if len(parts) >= 2 else "unknown"


def deliberate_clips(golden_events_csv: str | Path) -> set[str]:
    with open(golden_events_csv, newline="", encoding="utf-8") as f:
        return {r["clip"] for r in csv.DictReader(f) if r.get("selection") == "deliberate"}


def write_split_manifest(manifest: str | Path, split: str, out: str | Path) -> int:
    rows = [ln for ln in Path(manifest).read_text().splitlines() if ln.strip()]
    keep = [ln for ln in rows if json.loads(ln)["split"] == split]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(ln + "\n" for ln in keep))
    return len(keep)


def extract_test_poses(cfg: dict, root: str | Path, device: str = "cpu", fetch: bool = True):
    """Test poses with the same extractor and settings as train/val, into their own folder."""
    from behavior.actions.pose_extract import extract, rtmpose_fn
    from behavior.actions.pose_migrate import verify

    require_frozen(cfg)
    root = Path(root)
    out = root / cfg["test_pose_dir"]
    sub = out / "manifest_test.jsonl"
    n_rows = write_split_manifest(root / cfg["manifest"], "test", sub)
    written = extract(sub, root, out, rtmpose_fn(device), fetch=fetch)
    return {"rows": n_rows, "written": written, "verify": verify(sub, out, ("test",))}


def score_run(run_dir: str | Path, pose_dir: str | Path, split: str, device: str = "cpu"):
    """best.pt of a finished run on one split: (probs, dataset, classes, config)."""
    import torch
    import yaml

    from behavior.actions.dataset import PoseClips
    from behavior.actions.stgcn import build_model
    from behavior.actions.train import predict_probs

    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if ck["config"] != cfg:
        raise ValueError(f"{run_dir}: best.pt was trained with another config than config.yaml")
    classes = ck["classes"]
    model = build_model(cfg, len(classes))
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    ds = PoseClips(pose_dir, split, classes, cfg["data"])
    probs = predict_probs(model, ds, device, cfg["train"]["batch_size"])
    return probs, ds, classes, cfg


def predictions(probs: np.ndarray, empty: np.ndarray) -> np.ndarray:
    pred = probs.argmax(1)
    pred[empty] = -1  # empty skeleton: abstain, counted as wrong (D-E)
    return pred


def clip_bootstrap(y, pred, clips, k: int, n: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile interval of macro-F1, resampling whole clips with replacement."""
    clips = np.asarray(clips)
    ids = np.unique(clips)
    rows = {c: np.flatnonzero(clips == c) for c in ids}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = np.concatenate([rows[c] for c in rng.choice(ids, len(ids), replace=True)])
        stats.append(macro_f1(y[idx], pred[idx], k))
    a = (1 - level) / 2
    return [float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))]


def report(y, pred, classes, heights, clips, excluded: set[str], boot: dict) -> dict:
    """Every number the report needs for one model on one split."""
    k, clips = len(classes), np.asarray(clips)
    sites = np.array([site_of(c) for c in clips])
    keep = ~np.isin(clips, sorted(excluded))
    out = {
        "n": int(len(y)),
        "n_clips": int(len(np.unique(clips))),
        "macro_f1": macro_f1(y, pred, k),
        "accuracy": float((y == pred).mean()) if len(y) else None,
        "per_class_accuracy": per_class_accuracy(y, pred, classes),
        "n_abstained": int((pred < 0).sum()),
        "by_person_height": by_group(y, pred, heights, classes),
        "by_site": by_group(y, pred, sites, classes),
        "without_deliberate_clips": {
            "excluded_clips": sorted(excluded & set(clips.tolist())),
            "n": int(keep.sum()),
            "macro_f1": macro_f1(y[keep], pred[keep], k) if keep.any() else None,
        },
    }
    if len(y):
        out["macro_f1_ci_clip_bootstrap"] = clip_bootstrap(y, pred, clips, k, **boot)
    return out


def mean_sd(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n_seeds": int(len(v))}  # fmt: skip


def save_probs(path: Path, ds, probs: np.ndarray, classes: list[str]) -> None:
    from behavior.actions.train import save_probs as _save

    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path, ds, probs, classes)


def run_final(
    cfg: dict,
    root: str | Path,
    out: str | Path,
    device: str = "cpu",
    val_pose_dir: str | Path | None = None,
    test_pose_dir: str | Path | None = None,
) -> dict:
    """Val re-check, then test once, for every selected seed; then fusion if P2's runs are there.
    Pose folders default to the config's under `root`; pass verified local copies (pose_cache)."""
    from behavior.actions.train import git_state

    require_frozen(cfg)
    root, out = Path(root), Path(out)
    study = root / cfg["selected"]["study"]
    excluded = deliberate_clips(cfg["golden_events"])
    val_dir = Path(val_pose_dir or root / cfg["val_pose_dir"])
    test_dir = Path(test_pose_dir or root / cfg["test_pose_dir"])
    res: dict = {"code": git_state(), "config": cfg, "seeds": {}}
    for run in cfg["selected"]["runs"]:
        rd, od = study / run, out / run
        vp, vds, classes, _ = score_run(rd, val_dir, "val", device)
        ref = np.load(rd / "val_probs.npz")
        if list(ref["sample_ids"]) != vds.sample_ids:
            raise ValueError(f"{run}: val windows differ from the study's val_probs.npz")
        gap = float(np.abs(ref["probs"] - vp).max())
        if gap > cfg["val_recheck_atol"]:
            raise ValueError(f"{run}: re-scored val differs from the study (max {gap:.2g})")
        tp, tds, _, _ = score_run(rd, test_dir, "test", device)
        save_probs(od / "val_probs.npz", vds, vp, classes)
        save_probs(od / "test_probs.npz", tds, tp, classes)
        y, clips = tds.labels, [clip_of(s.video) for s in tds.samples]
        seed_res = {
            "val_recheck_max_abs_diff": gap,
            "val_macro_f1": macro_f1(vds.labels, predictions(vp, vds.empty), len(classes)),
            "test": report(
                y,
                predictions(tp, tds.empty),
                classes,
                tds.height_bins,
                clips,
                excluded,
                cfg["bootstrap"],
            ),  # fmt: skip
        }
        res["seeds"][run] = seed_res
        (out / "final.json").write_text(json.dumps(res, indent=1, default=str))
    s = res["seeds"].values()
    res["summary"] = {
        "val_macro_f1": mean_sd([r["val_macro_f1"] for r in s]),
        "test_macro_f1": mean_sd([r["test"]["macro_f1"] for r in s]),
        "test_macro_f1_without_deliberate_clips": mean_sd(
            [r["test"]["without_deliberate_clips"]["macro_f1"] for r in s]
        ),
    }
    (out / "final.json").write_text(json.dumps(res, indent=1, default=str))
    if delivered(cfg, root):
        res["fusion"] = run_fusion(cfg, root, out)
    return res


def delivered(cfg: dict, root: str | Path) -> dict[str, Path]:
    """P2's models whose run folder is set in the config and exists: name -> folder."""
    return {
        name: Path(root) / d
        for name, d in (cfg.get("p2_runs") or {}).items()
        if d and (Path(root) / d).is_dir()
    }


def check_p2_val(cfg: dict, root: str | Path) -> dict:
    """Before any test: do P2's val probabilities line up with ours (same windows, labels and
    class order)? Uses the study's val_probs.npz of every selected seed; never reads test."""
    from behavior.actions.fusion import choose_weight, load_aligned

    root = Path(root)
    study = root / cfg["selected"]["study"]
    out = {}
    for name, d in delivered(cfg, root).items():
        rows = {}
        for run in cfg["selected"]["runs"]:
            pa, pb, y, classes, (ea, eb), dropped = load_aligned(study / run, d, "val")
            k = len(classes)
            rows[run] = {
                "n_matched": int(len(y)),
                "dropped": dropped,
                "keypoint_macro_f1": macro_f1(y, np.where(ea, -1, pa.argmax(1)), k),
                "p2_macro_f1": macro_f1(y, np.where(eb, -1, pb.argmax(1)), k),
                "weight_keypoint": choose_weight(pa, pb, y),
            }
        out[name] = rows
    return out


def frozen_weights_yaml(check: dict, fuse_with: str) -> str:
    """The `frozen_fusion_weights` block to commit in p1_final.yaml, from check_p2_val."""
    rows = check[fuse_with]
    body = "".join(f"    {r}: {v['weight_keypoint']}\n" for r, v in rows.items())
    return f"frozen_fusion_weights:\n  {fuse_with}:\n{body}"


def run_fusion(cfg: dict, root: str | Path, final_dir: str | Path) -> dict:
    """From the keypoint probabilities a finished final evaluation saved (no re-scoring): every
    delivered P2 model alone on the matched test windows, and the fusion with `fuse_with` at the
    weight frozen before test (re-chosen on val here and required to be the same). Writes
    fusion.json next to final.json."""
    from behavior.actions import fusion

    require_frozen(cfg)
    final_dir = Path(final_dir)
    frozen = cfg["frozen_fusion_weights"][cfg["fuse_with"]]
    res: dict = {}
    for name, d in delivered(cfg, root).items():
        per_seed = {
            run: fusion.run(final_dir / run, d, final_dir / run / f"fusion-{name}")
            for run in cfg["selected"]["runs"]
        }
        models = ("a", "b")
        if name == cfg["fuse_with"]:
            for run, r in per_seed.items():
                if abs(r["weight_a"] - frozen[run]) > 1e-9:
                    msg = f"val now chooses {r['weight_a']}, frozen {frozen[run]}"
                    raise ValueError(f"{run}: {msg}: P2's val file changed after freezing")
            models = ("a", "b", "fused")
        else:
            for r in per_seed.values():
                r.pop("fused"), r.pop("weight_a"), r.pop("weight_chosen_on")  # not in the protocol
        s = per_seed.values()
        res[name] = {
            "seeds": per_seed,
            "summary": {f"{m}_macro_f1": mean_sd([r[m]["macro_f1"] for r in s]) for m in models},
        }
    (final_dir / "fusion.json").write_text(json.dumps(res, indent=1, default=str))
    return res
