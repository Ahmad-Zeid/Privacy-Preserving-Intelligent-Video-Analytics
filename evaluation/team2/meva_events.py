"""Real event evaluation on MEVA validation clips, with MEVA's own activity labels as true events.

    python -m evaluation.team2.meva_events --ann-dir ANN --pred-tracks TEAM1_DIR --out OUT \\
        [--actions-model outputs/study-v2-review/W32-s0/best.pt]

ANN holds MEVA's <clip>.activities.yml (and .types.yml + .geom.yml for ground-truth tracks), in
any sub-folder (MEVA's own layout or flat);
TEAM1_DIR holds <clip>/tracks.jsonl (Team 1's layout). Clips: configs/meva_eval.yaml (validation
only, decision 0010; a clip of the test split or the golden set is refused).

For every clip, the pipeline (behavior.run) runs on two track sources:
- team1: Team 1's predicted tracks (detector + tracker + pose);
- gt: MEVA's ground-truth boxes, built by behavior/ownership/meva_pairs.py (no keypoints, so the
  action model adds nothing there), when the clip's geom.yml is in ANN;
and two ownership sources: the rules, and the learned model of configs/ownership/pipeline.yaml
(its threshold and switch hold), given by path so that a model that cannot load fails instead of
falling back to the rules.

True events come only from MEVA activities mapped in configs/meva_eval.yaml `true_events`, which no
rule here produces. Only those indicator types are scored (P/R/F1, tolerance from indicators.yaml);
predictions of other types have no independent label and are counted, not scored. Per scored type:
support, Wilson 95% intervals, and the failure cases (missed labels with the nearest prediction;
predictions with no label).
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import Counter
from pathlib import Path

import yaml

from behavior.ownership import meva_pairs
from behavior.run import PIPELINE_CFG
from behavior.run import run as run_behavior
from contracts.schemas import Event, Evidence
from contracts.validate import iter_records
from evaluation.common.event_matching import match_events
from evaluation.team2.score import git_commit, score

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
CFG = CONFIGS / "meva_eval.yaml"
SPLITS = ROOT / "data" / "splits"


def load_cfg(path: Path = CFG) -> dict:
    return yaml.safe_load(path.read_text())


def check_validation_only(clips: list[str], splits_dir: Path = SPLITS) -> None:
    """Refuse any clip that is a golden clip or not in the validation split (decision 0010)."""
    val = {line.split(",")[1] for line in (splits_dir / "val.csv").read_text().splitlines()[1:]}
    golden_file = splits_dir / "golden_clips.txt"
    golden = set(golden_file.read_text().split()) if golden_file.exists() else set()
    bad = [c for c in clips if c not in val or c in golden]
    if bad:
        raise SystemExit(f"not validation clips (decision 0010): {bad}")


def true_events(clip: str, activities: Path, cfg: dict) -> list[Event]:
    """MEVA activities of `true_events` as Event records (times in seconds of the video)."""
    fps = cfg["video_fps"]
    out = []
    for a in meva_pairs.read_activities(activities, cfg["true_events"]):
        start, end = a["span"]
        out.append(
            Event(
                event_id=f"{clip}:{a['act_id']}",
                video_id=clip,
                type=a["label"],
                t_start=round(start / fps, 3),
                t_end=round(end / fps, 3),
                confidence=1.0,
                evidence=Evidence(
                    rule="meva_activity",
                    values={"act_id": a["act_id"], "frames": [start, end], "actors": a["actors"]},
                ),
            )
        )
    return out


def gt_tracks(clip: str, ann_dir: Path, out: Path) -> Path | None:
    """MEVA ground-truth boxes as tracks.jsonl (meva_pairs settings), or None without geom.yml."""
    files = {k: ann_dir / f"{clip}.{k}.yml" for k in ("types", "geom")}
    if not all(p.exists() for p in files.values()):
        return None
    mcfg = meva_pairs.load_config()
    step = mcfg["video_fps"] // mcfg["sample_fps"]
    per_frame = meva_pairs.read_geom(files["geom"], lambda f: f % step == 0)
    frames, _ = meva_pairs.clip_tracks(
        clip, meva_pairs.read_types(files["types"]), per_frame, max(per_frame, default=0), mcfg
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(fr.model_dump_json() + "\n" for fr in frames))
    return out


def has_keypoints(tracks: Path) -> bool:
    for fr in iter_records("tracks", tracks):
        if any(t.kpts is not None for t in fr.tracks):
            return True
    return False


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval of a proportion k / n (None when n = 0)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def failures(true: list[Event], pred: list[Event], tol: float) -> dict:
    """Missed labels (with the nearest prediction of the same type, and of any scored type) and
    predictions with no label."""
    m = match_events(pred, true, tol)

    def nearest(e: Event, types: set[str]):
        cands = [p for p in pred if p.video_id == e.video_id and p.type in types]
        if not cands:
            return None
        p = min(cands, key=lambda p: abs(p.t_start - e.t_start))
        return {"type": p.type, "t_start": p.t_start, "offset_s": round(p.t_start - e.t_start, 2)}

    scored = {e.type for e in true} | {e.type for e in pred}
    return {
        "missed": [
            {
                "video_id": e.video_id,
                "type": e.type,
                "t_start": e.t_start,
                "t_end": e.t_end,
                "act_id": e.evidence.values.get("act_id"),
                "nearest_same_type": nearest(e, {e.type}),
                "nearest_any_scored": nearest(e, scored),
            }  # fmt: skip
            for e in m.false_negatives
        ],
        "unlabeled_predictions": [
            {
                "video_id": e.video_id,
                "type": e.type,
                "t_start": e.t_start,
                "persons": e.persons,
                "objects": e.objects,
                "rule": e.evidence.rule,
                "confirmation": e.evidence.values.get("confirmation"),
            }  # fmt: skip
            for e in m.false_positives
        ],
    }


def score_run(true: list[Event], pred: list[Event], indicators_cfg: dict, scored: set[str]) -> dict:
    tol = indicators_cfg["defaults"]["event_match_tolerance_s"]
    kept = [e for e in pred if e.type in scored]
    with warnings.catch_warnings():  # clips with no MEVA label of these types are expected here
        warnings.filterwarnings("ignore", message="predicted events on videos with no true events")
        res = score(true, kept, indicators_cfg)["events"]
    for c in res["per_type"].values():
        c["precision_ci95"] = wilson(c["tp"], c["n_pred"])
        c["recall_ci95"] = wilson(c["tp"], c["n_true"])
    for t in sorted(scored - set(res["per_type"])):  # a scored type with no label, no prediction
        res["per_type"][t] = {"n_true": 0, "n_pred": 0, "tp": 0, "fp": 0, "fn": 0}
    res["unscored_predictions"] = dict(Counter(e.type for e in pred if e.type not in scored))
    res["failures"] = failures(true, kept, tol)
    return res


def run(
    ann_dir: Path,
    pred_dir: Path,
    out: Path,
    actions_model: Path | None,
    cfg: dict,
    clips: list[str] | None = None,
    pipeline_cfg: Path = PIPELINE_CFG,
    reuse: bool = False,
) -> dict:
    """`reuse`: keep a pipeline output already in OUT/runs (same inputs) instead of rerunning it."""
    clips = clips or cfg["clips"]
    check_validation_only(clips)
    indicators_cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    pc = yaml.safe_load(pipeline_cfg.read_text())
    model = ROOT / pc["model"]
    if not model.exists():
        raise SystemExit(f"{model} not found: the learned ownership cannot run (no fallback here)")
    ownerships = {
        "rules": {"ownership_model": "rules"},
        "transformer": {
            "ownership_model": model,
            "ownership_threshold": pc["min_prob"],
            "ownership_switch_hold_s": pc["switch_hold_s"],
        },  # fmt: skip
    }
    scored = set(cfg["true_events"].values())
    true: list[Event] = []
    preds: dict[str, list[Event]] = {}
    inventory = {}
    folders = meva_pairs.find_clips(ann_dir)
    missing = [c for c in clips if c not in folders]
    if missing:
        raise SystemExit(f"no MEVA activities.yml under {ann_dir} for {missing}")
    for clip in clips:
        true += true_events(clip, folders[clip] / f"{clip}.activities.yml", cfg)
        sources = {"team1": pred_dir / clip / "tracks.jsonl"}
        g = gt_tracks(clip, folders[clip], out / "gt_tracks" / clip / "tracks.jsonl")
        if g is not None:
            sources["gt"] = g
        inventory[clip] = sorted(sources)
        for src, tracks in sources.items():
            am = actions_model if actions_model and has_keypoints(tracks) else None
            for own, kw in ownerships.items():
                d = out / "runs" / src / own / clip
                if not (reuse and (d / "events.jsonl").exists()):
                    run_behavior(tracks, d, None, am, **kw)
                evs = iter_records("events", d / "events.jsonl")
                preds.setdefault(f"{src}/{own}", []).extend(evs)
    # Score each source on the clips it covers, so team1 and gt compare on the same clips.
    covered = {s: {c for c, srcs in inventory.items() if s in srcs} for s in ("team1", "gt")}
    common = covered["team1"] & covered["gt"]
    results = {}
    for key, pred in preds.items():
        src = key.split("/")[0]
        for scope, clip_set in (("own_clips", covered[src]), ("common_clips", common)):
            if not clip_set:
                continue
            t = [e for e in true if e.video_id in clip_set]
            p = [e for e in pred if e.video_id in clip_set]
            results.setdefault(key, {})[scope] = score_run(t, p, indicators_cfg, scored)
    res = {
        "commit": git_commit(),
        "split": "val",
        "clips": inventory,
        "common_clips": sorted(common),
        "true_events": dict(Counter(e.type for e in true)),
        "true_events_per_clip": {
            c: dict(Counter(e.type for e in true if e.video_id == c)) for c in clips
        },  # fmt: skip
        "scored_types": sorted(scored),
        "ownership": {
            "rules": "behavior/ownership/rules.py",
            "transformer": {
                "model": pc["model"],
                "min_prob": pc["min_prob"],
                "switch_hold_s": pc["switch_hold_s"],
            },
        },  # fmt: skip
        "actions_model": None if actions_model is None else str(actions_model),
        "event_match_tolerance_s": indicators_cfg["defaults"]["event_match_tolerance_s"],
        "results": results,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "meva_events.json").write_text(json.dumps(res, indent=1))
    (out / "true_events.jsonl").write_text("".join(e.model_dump_json() + "\n" for e in true))
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--pred-tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--actions-model", type=Path, default=None)
    p.add_argument("--reuse", action="store_true", help="keep pipeline outputs already in OUT")
    a = p.parse_args(argv)
    res = run(a.ann_dir, a.pred_tracks, a.out, a.actions_model, load_cfg(), reuse=a.reuse)
    print(f"true events (MEVA labels): {res['true_events']}")
    for key, r in res["results"].items():
        for scope, s in r.items():
            for t, c in s["per_type"].items():
                print(f"{key:20s} {scope:12s} {t:20s} support {c['n_true']:3d} "
                      f"pred {c['n_pred']:4d} "
                      f"tp {c['tp']:3d} P {c.get('precision', 0):.3f} R {c.get('recall', 0):.3f} "
                      f"F1 {c.get('f1', 0):.3f}")  # fmt: skip
    print(f"-> {a.out / 'meva_events.json'}")


if __name__ == "__main__":
    main()
