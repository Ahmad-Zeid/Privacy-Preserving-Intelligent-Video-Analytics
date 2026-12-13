"""Final event evaluation on Team 2's golden event clips (decision 0008; 0010 rule 4).

    python -W error::UserWarning -m evaluation.team2.golden_eval --truth GOLDEN.jsonl \\
        --clips GOLDEN.jsonl.clips.txt --ann-dir MEVA_ANN --out OUT \\
        [--pred-tracks TEAM1_DIR] [--actions-model W32.pt]

Truth: the hand labels of evaluation/team2/GOLDEN_EVENTS.md (audited first with golden_audit.py).
The pipeline (behavior.run, configs as committed) runs on each track source it has:
- gt (D5): MEVA's ground-truth boxes from geom.yml (meva_pairs settings; no keypoints, so the
  action model adds no evidence there). MEVA boxes only the people and objects of its own
  activities, so an object no MEVA activity involves is invisible to this run;
- team1 (D6): Team 1's predicted tracks, `<TEAM1_DIR>/<clip>/tracks.jsonl`, when given.
Ownership: P3's transformer at the frozen threshold and switch hold of
configs/ownership/pipeline.yaml (primary), and the rules (baseline). The model is passed by
path, so a model that cannot load fails instead of falling back to the rules; run with
`-W error::UserWarning` so any other fallback warning stops the run.

Held-out guards: the clip list must be exactly the golden event clips; the commit is recorded and
the code and configs the run reads must be committed (no uncommitted change under behavior/,
configs/ or evaluation/); a second run into the same OUT is refused unless --rerun-reason says why
(kept in the output). Nothing here chooses a threshold.

Scoring (evaluation/team2/score.py, ±`event_match_tolerance_s` on start, one-to-one per video and
type, track ids not compared): the indicator types with golden labels in scope (the four object
types; zone types need zone files the MEVA cameras do not have and are reported as unscorable,
their predictions counted). Micro = TP/FP/FN pooled over the scored types; macro = mean F1 over
the scored types. Per type: Wilson 95 % intervals; per clip: counts; failures listed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from behavior.run import PIPELINE_CFG
from behavior.run import run as run_behavior
from contracts.schemas import Event
from contracts.validate import iter_records
from evaluation.team2.golden_audit import ZONE_TYPES, golden_event_clips
from evaluation.team2.meva_events import CONFIGS, ROOT, gt_tracks, has_keypoints, score_run
from evaluation.team2.score import git_commit

FROZEN_PATHS = ("behavior", "configs", "evaluation")


def check_clips(clips: list[str]) -> None:
    golden = golden_event_clips()
    if sorted(clips) != sorted(golden):
        raise SystemExit(f"clip list must be exactly the golden event clips: {sorted(golden)}")


def check_committed() -> None:
    r = subprocess.run(
        ["git", "status", "--porcelain", "--", *FROZEN_PATHS],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    if r.stdout.strip():
        raise SystemExit(f"commit the code and configs before a held-out run:\n{r.stdout}")


def coverage(tracks: Path) -> dict:
    """What the pipeline sees: time span, gaps, people, objects, keypoints."""
    ts, persons, objects, kpts, boxes = [], set(), set(), 0, 0
    for fr in iter_records("tracks", tracks):
        ts.append(fr.t)
        for t in fr.tracks:
            boxes += 1
            (persons if t.cls == "person" else objects).add(t.track_id)
            kpts += t.kpts is not None
    gaps = [b - a for a, b in zip(ts, ts[1:], strict=False)]
    return {
        "t_first": ts[0] if ts else None,
        "t_last": ts[-1] if ts else None,
        "n_frames": len(ts),
        "max_gap_s": round(max(gaps), 3) if gaps else None,
        "person_ids": len(persons),
        "object_ids": len(objects),
        "share_boxes_with_kpts": round(kpts / boxes, 3) if boxes else 0.0,
    }


def run(
    truth: Path,
    clips_file: Path,
    ann_dir: Path,
    out: Path,
    pred_dir: Path | None = None,
    actions_model: Path | None = None,
    rerun_reason: str | None = None,
    pipeline_cfg: Path = PIPELINE_CFG,
    rgb_dir: Path | None = None,
) -> dict:
    """`rgb_dir`: P2's per-person RGB scores on the Team 1 tracks (behavior/actions/rgb_runtime.py,
    <rgb_dir>/<clip>/rgb_scores.jsonl), fused with the keypoint scores at the frozen weight. Action
    scores are event evidence only, so they do not change which events are found."""
    clips = clips_file.read_text().split()
    check_clips(clips)
    check_committed()
    result_file = out / "golden_eval.json"
    if result_file.exists() and not rerun_reason:
        raise SystemExit(f"{result_file} exists: a held-out rerun needs --rerun-reason")
    indicators_cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    pc = yaml.safe_load(pipeline_cfg.read_text())
    model = ROOT / pc["model"]
    if not model.exists():
        raise SystemExit(f"{model} not found: the learned ownership cannot run (no fallback here)")
    ownerships = {
        "transformer": {
            "ownership_model": model,
            "ownership_threshold": pc["min_prob"],
            "ownership_switch_hold_s": pc["switch_hold_s"],
        },
        "rules": {"ownership_model": "rules"},
    }
    true = [Event.model_validate_json(x) for x in truth.read_text().splitlines() if x.strip()]
    if {e.video_id for e in true} - set(clips):
        raise SystemExit("truth has events on clips outside the clip list")
    scored = {t for t in indicators_cfg["indicators"] if t not in ZONE_TYPES}

    preds: dict[str, list[Event]] = {}
    inventory: dict[str, dict] = {}
    for clip in clips:
        sources = {}
        g = gt_tracks(clip, ann_dir, out / "gt_tracks" / clip / "tracks.jsonl")
        if g is not None:
            sources["gt"] = g
        if pred_dir is not None and (pred_dir / clip / "tracks.jsonl").exists():
            sources["team1"] = pred_dir / clip / "tracks.jsonl"
        inventory[clip] = {src: coverage(p) for src, p in sources.items()}
        for src, tracks in sources.items():
            am = actions_model if actions_model and has_keypoints(tracks) else None
            inventory[clip][src]["actions_model"] = None if am is None else str(am)
            for own, kw in ownerships.items():
                d = out / "runs" / src / own / clip
                rgb = (
                    None
                    if rgb_dir is None or src != "team1" or am is None
                    else rgb_dir / clip / "rgb_scores.jsonl"
                )
                if rgb is not None and not rgb.exists():
                    raise SystemExit(f"{rgb} missing: score every Team 1 golden clip or none")
                inventory[clip][src]["rgb_scores"] = None if rgb is None else str(rgb)
                run_behavior(tracks, d, None, am, **kw, rgb_scores=rgb)
                preds.setdefault(f"{src}/{own}", []).extend(
                    iter_records("events", d / "events.jsonl")
                )

    results = {}
    for key, pred in preds.items():
        src = key.split("/")[0]
        covered = sorted(c for c in clips if src in inventory[c])
        t = [e for e in true if e.video_id in covered]
        p = [e for e in pred if e.video_id in covered]
        r = score_run(t, p, indicators_cfg, scored)
        f1s = [r["per_type"][x]["f1"] for x in sorted(scored) if r["per_type"][x].get("n_true")]
        r["macro_f1_supported_types"] = round(sum(f1s) / len(f1s), 4) if f1s else None
        r["clips"] = covered
        r["per_clip"] = {
            c: {
                "true": dict(Counter(e.type for e in t if e.video_id == c)),
                "pred": dict(Counter(e.type for e in p if e.video_id == c)),
                "scored": score_run(
                    [e for e in t if e.video_id == c],
                    [e for e in p if e.video_id == c],
                    indicators_cfg,
                    scored,
                )["micro"],
            }
            for c in covered
        }
        results[key] = r
    res = {
        "commit": git_commit(),
        "rerun_reason": rerun_reason,
        "truth": {
            "file": truth.name,
            "n": len(true),
            "per_type": dict(Counter(e.type for e in true)),
        },
        "clips": clips,
        "inventory": inventory,
        "scored_types": sorted(scored),
        "unscorable_types": sorted(ZONE_TYPES),
        "ownership": {
            "transformer": {
                "model": pc["model"],
                "min_prob": pc["min_prob"],
                "switch_hold_s": pc["switch_hold_s"],
            },
            "rules": "rules",
        },  # fmt: skip
        "actions_model": None if actions_model is None else str(actions_model),
        "rgb_dir": None if rgb_dir is None else str(rgb_dir),
        "event_match_tolerance_s": indicators_cfg["defaults"]["event_match_tolerance_s"],
        "results": results,
    }
    out.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pred-tracks", type=Path)
    p.add_argument("--actions-model", type=Path)
    p.add_argument("--rerun-reason")
    p.add_argument("--rgb-dir", type=Path, help="P2's per-person RGB scores on the Team 1 tracks")
    a = p.parse_args(argv)
    res = run(
        a.truth,
        a.clips,
        a.ann_dir,
        a.out,
        a.pred_tracks,
        a.actions_model,
        a.rerun_reason,
        rgb_dir=a.rgb_dir,
    )
    for key, r in res["results"].items():
        m = r["micro"]
        m, macro = r["micro"], r["macro_f1_supported_types"]
        print(f"{key}: micro P {m['precision']} R {m['recall']} F1 {m['f1']} "
              f"(tp {m['tp']} fp {m['fp']} fn {m['fn']}), macro {macro}")  # fmt: skip


if __name__ == "__main__":
    main()
