"""Pre-flight checks for the thinning study (val only; run before any thinned model is trained).

`run_checks` writes <out>/thinning_checks.json; `run_thinning_study` is launched only with the
plan `approved_plan` derives from it (same code commit). Checks:

1. Same data as the seed-0 baselines: the verified pose copy has the content fingerprint the
   window study recorded, and the datasets built now have the fingerprint (sample id, split,
   label) and sizes stored in each baseline's metrics.json.
2. Same preprocessing, architecture and evaluation: each seed-0 baseline is re-scored with the
   current code (its checkpoint must load into the current model strictly), and `original`,
   `central_k` and `freeze` must reproduce the stored window_study.json exactly (macro-F1 and
   confusion matrix), and `original` its metrics.json val macro-F1. The re-scoring is the run's
   study_v2.json, reused by the study.
With `baselines: fresh` in the study config (a new dataset version, e.g. v2: no trained baseline
exists to reproduce), checks 1-2 are recorded as not applicable and the base runs are trained by the
study itself; the pose copy's fingerprint is stored on the first call and must match on every later
call, so the whole study runs on one dataset.

3. Per thinning variant and window length: the fill-pattern artifact screen
   (`thinning.pattern_screen`) and the class-wise distortion report
   (`thinning.distortion_report`) on the training windows. A variant is approved only if both
   pass at every window length (no new fill-pattern cue, no new gaps in any class).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from behavior.actions.dataset import PoseClips
from behavior.actions.thinning import distortion_report, pattern_screen
from behavior.actions.train import dataset_record, git_state, write_atomic
from behavior.actions.window_study import (
    STUDY_FILE,
    _study_data,
    _study_run,
    run_name,
    study_config,
)

CHECKS_FILE = "thinning_checks.json"
REPRODUCED = ("original", "central_k", "freeze")


def compare_study(old: dict, new: dict, metrics: dict) -> dict:
    """Stored first-study results vs the current code's re-scoring of the same checkpoint."""
    out, ok = {}, True
    for c in REPRODUCED:
        a, b = old["conditions"][c], new["conditions"][c]
        same_cm = a["confusion_matrix"] == b["confusion_matrix"]
        d = abs(a["macro_f1"] - b["macro_f1"])
        out[c] = {"stored": a["macro_f1"], "now": b["macro_f1"], "same_confusion": same_cm}
        ok &= same_cm and d < 1e-9
    m = abs(metrics["val"]["macro_f1"] - new["conditions"]["original"]["macro_f1"])
    out["metrics_val_macro_f1"] = {"stored": metrics["val"]["macro_f1"], "matches": m < 1e-9}
    out["ok"] = bool(ok and m < 1e-9)
    return out


def run_checks(
    S: dict, base: dict, cache: str | Path, out: str | Path, pose_cache: dict, device: str
) -> dict:
    cache, out = Path(cache), Path(out)
    classes = base["classes"]
    base_sizes = S["plan"]["base"]["sizes"]
    res: dict = {"commit": git_state().get("commit"), "dirty": git_state().get("dirty")}

    fresh = S.get("baselines") == "fresh"
    res["baselines_mode"] = "fresh" if fresh else "reproduce"
    ref = out / "pose_cache.json"  # written by the window study, or below for a fresh study
    if fresh and not ref.exists():
        out.mkdir(parents=True, exist_ok=True)
        write_atomic(ref, json.dumps(pose_cache, indent=1))
    stored = json.loads(ref.read_text())
    res["pose_cache"] = {
        "stored": stored["content_fingerprint"],
        "now": pose_cache["content_fingerprint"],
        "ok": stored["content_fingerprint"] == pose_cache["content_fingerprint"],
    }

    res["baselines"], res["variants"] = {}, {}
    for frames in base_sizes:
        run = out / run_name(frames, "base", 0)
        cfg = study_config(base, frames)
        dc = cfg["data"]
        tr, va = _study_data(cache, frames, classes, dc)
        te = PoseClips(cache, "test", classes, dc)  # as in training: no test poses exist
        rec = dataset_record({"train": tr, "val": va, "test": te})
        if fresh:
            res["baselines"][f"W{frames}"] = {
                "data": {"fingerprint": rec["fingerprint"], "n": rec["n"]},
                "rescored": "not applicable: new dataset version, base runs trained fresh",
                "ok": True,
            }
            _screen_variants(S, res, frames, tr, va, classes)
            continue
        metrics = json.loads((run / "metrics.json").read_text())
        data_ok = (
            rec["fingerprint"] == metrics["data"]["fingerprint"]
            and rec["n"] == metrics["data"]["n"]
            and rec["dropped_low_pose"] == metrics["data"]["dropped_low_pose"]
        )
        _study_run(
            base,
            run,
            frames,
            0,
            str(cache),
            S["probe_points"],
            False,
            device,
            study_file=STUDY_FILE,
        )  # strict state-dict load = same architecture
        cmp = compare_study(
            json.loads((run / "window_study.json").read_text()),
            json.loads((run / STUDY_FILE).read_text()),
            metrics,
        )
        res["baselines"][f"W{frames}"] = {
            "data": {"fingerprint": rec["fingerprint"], "n": rec["n"], "ok": data_ok},
            "rescored": cmp,
            "env_then": metrics.get("env"),
            "ok": bool(data_ok and cmp["ok"]),
        }
        _screen_variants(S, res, frames, tr, va, classes)
    for by in res["variants"].values():
        by["passes"] = all(x["passes"] for k, x in by.items() if k.startswith("W"))
    res["baselines_ok"] = all(b["ok"] for b in res["baselines"].values())
    res["ok"] = bool(res["pose_cache"]["ok"] and res["baselines_ok"])
    write_atomic(out / CHECKS_FILE, json.dumps(res, indent=1, default=float))
    return res


def _screen_variants(S: dict, res: dict, frames: int, tr, va, classes) -> None:
    """Check 3 for every thinning variant planned at this window length (writes into res)."""
    for variant, spec in S["plan"].items():
        if not spec.get("thinning") or frames not in spec["sizes"]:
            continue
        rng = np.random.default_rng(S["screen"]["seed"])
        train_w = [tr.train_window(i, rng) for i in range(len(tr))]
        scr = pattern_screen(
            train_w,
            tr.labels,
            [w for _, w in va.eval_windows],
            va.labels,
            classes,
            spec["thinning"],
            seed=S["screen"]["seed"],
            tolerance=S["screen"]["tolerance"],
        )
        dist = distortion_report(
            train_w, tr.labels, classes, spec["thinning"], seed=S["screen"]["seed"]
        )
        res["variants"].setdefault(variant, {})[f"W{frames}"] = {
            "screen": scr,
            "distortion": dist,
            "passes": bool(scr["passes"] and dist["no_new_gaps"]),
        }


def approved_plan(S: dict, checks: dict, commit: str | None) -> dict:
    """The baseline plus every variant that passed, if the checks passed with this code."""
    if not checks["ok"]:
        raise RuntimeError("pre-flight checks failed: see thinning_checks.json")
    if checks["commit"] != commit or checks.get("dirty"):
        raise RuntimeError(
            f"checks were run at {checks['commit']} (dirty={checks.get('dirty')}), code is now "
            f"{commit}: rerun hz-thinning-checks.ipynb"
        )
    return {
        k: v
        for k, v in S["plan"].items()
        if k == "base" or checks["variants"].get(k, {}).get("passes")
    }
