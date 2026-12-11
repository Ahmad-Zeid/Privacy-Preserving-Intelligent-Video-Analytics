"""Score an ownership model on MEVA val pairs and on synthetic val scenes: one line of the
rules vs GRU vs transformer table.

    python -m evaluation.team2.ownership_eval --model rules --meva-dir outputs/meva_pairs/val \\
        --out outputs/ownership_eval/rules_val.json [--wandb]

- MEVA (behavior/ownership/meva_pairs.py output): **owner agreement**. MEVA has no owner labels,
  only the people who took part in each object activity. For every (activity, object): is the
  predicted owner, at the last moment of the activity where the object is in the predictions, one
  of its people? Reported overall, per label and per object type (bag vs other), with the share of
  objects that got no owner, and the chance level of picking one of the people seen near the
  activity at random.
  MEVA boxes an object only while an activity happens to it (median track about 1 s), so this tests
  who interacts with the object, not ownership kept over minutes (synthetic scenes test that).
- Synthetic val scenes (exact labels): owner accuracy, state accuracy and time to correct owner
  (evaluation/team2/ownership_metrics.py), over all frames and over the frames where the detector
  found the object (the threshold is picked on the latter).
- Learned models: the owner threshold (`inference.min_prob`) is swept over `tune.thresholds`, with
  the model run once per video. Every threshold is reported; the best one on these validation sets
  (`tune.criterion`) is named and its scores are the model's headline scores. Rules and nearest
  have no threshold.

Settings in configs/ownership/eval.yaml. Validation data only: the script refuses a MEVA folder
built from the test split. `--synthetic-test val_result.json` scores the synthetic test scenes
once, at the threshold that result picked on validation (the final table; nothing is tuned on it).
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml

from contracts.schemas import OwnershipFrame, TracksFrame
from evaluation.team2.ownership_metrics import owner_metrics
from evaluation.team2.score import git_commit

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# tracks of one video -> {threshold: its ownership frames}; key None = a model with no threshold
Model = Callable[[list[TracksFrame]], dict[float | None, list[OwnershipFrame]]]


def load_model(name: str, ckpt: Path | None = None, thresholds: list[float] | None = None) -> Model:
    """tracks of one video -> ownership.jsonl records per threshold. New models register here.
    "learned": a model.pt from behavior/ownership/train.py (mlp, gru, lstm, transformer) or a
    model.joblib from behavior/ownership/classic.py (logreg, gbm), run at each of `thresholds`
    (default: its inference.min_prob)."""
    indicators = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())["indicators"]
    if name == "rules":
        from behavior.ownership import rules

        cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
        return lambda frames: {None: rules.compute_ownership(frames, cfg, indicators)}
    if name == "nearest":  # the skeleton's placeholder, as a floor
        from behavior.ownership import nearest_person

        cfg = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
        return lambda frames: {None: nearest_person.compute_ownership(frames, cfg, indicators)}
    if name == "learned":
        if ckpt is None:
            raise ValueError("--ckpt is required for --model learned")
        from behavior.ownership import learned

        if ckpt.suffix == ".joblib":
            from behavior.ownership import classic

            net, cfg = classic.load(ckpt)
        else:
            net, cfg = learned.load_checkpoint(ckpt)
        rules_cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
        ths = thresholds or [cfg["inference"]["min_prob"]]
        return lambda frames: learned.compute_ownership(
            frames, net, cfg, rules_cfg, indicators, thresholds=ths
        )
    raise ValueError(f"unknown model {name!r}")


def _group_activities(pairs: list[dict]) -> list[dict]:
    """One entry per (video, activity, object): its type, people and the people seen near it."""
    groups: dict[tuple, dict] = {}
    for p in pairs:
        g = groups.setdefault(
            (p["video_id"], p["act_id"], p["object_id"]),
            {**{k: p[k] for k in ("video_id", "act_id", "object_id", "label")},
             "object_type": p.get("object_type", "unknown"),
             "t_start": p["t_start"], "t_end": p["t_end"], "persons": set(), "near": set()},
        )  # fmt: skip
        g["persons"].add(p["person_id"])
        g["near"].update(p["distractors"])
    return list(groups.values())


def pair_agreement(
    pred: dict[str, list[OwnershipFrame]], pairs: list[dict], max_offset_s: float, at: str = "end"
) -> dict:
    """Owner agreement on MEVA activities. `pred`: video -> its ownership frames, sorted by t."""
    times = {v: [f.t for f in frs] for v, frs in pred.items()}
    # (object type, label) -> [agree, no owner, n, sum of chance]
    counts: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0, 0, 0.0])
    for g in _group_activities(pairs):
        # MEVA boxes an object only while an activity happens to it, so its track may end before
        # t_end: use the last (or first) predicted frame inside the activity that has the object.
        frs, ts = pred.get(g["video_id"], []), times.get(g["video_id"], [])
        lo = bisect.bisect_left(ts, g["t_start"] - max_offset_s)
        hi = bisect.bisect_right(ts, g["t_end"] + max_offset_s)
        order = range(hi - 1, lo - 1, -1) if at == "end" else range(lo, hi)
        owner = next((o.owner_track_id for j in order for o in frs[j].objects
                      if o.object_track_id == g["object_id"]), None)  # fmt: skip
        c = counts[(g["object_type"], g["label"])]
        c[0] += owner in g["persons"]
        c[1] += owner is None
        c[2] += 1
        c[3] += len(g["persons"]) / (len(g["persons"]) + len(g["near"] - g["persons"]))

    def row(keep) -> dict:
        agree, none, n, chance = (sum(c[k] for key, c in counts.items() if keep(key))
                                  for k in range(4))  # fmt: skip
        if not n:
            return {"agreement": None, "no_owner": None, "n": 0, "chance": None}
        return {"agreement": round(agree / n, 4), "no_owner": round(none / n, 4), "n": int(n),
                "chance": round(chance / n, 4)}  # fmt: skip

    labels = sorted({lab for _, lab in counts})
    types = sorted({typ for typ, _ in counts})
    return {
        "at": at,
        **row(lambda key: True),
        "per_label": {lab: row(lambda key, lab=lab: key[1] == lab) for lab in labels},
        "per_object_type": {
            typ: {
                **row(lambda key, typ=typ: key[0] == typ),
                "per_label": {
                    lab: row(lambda key, typ=typ, lab=lab: key == (typ, lab))
                    for lab in labels
                    if (typ, lab) in counts
                },
            }
            for typ in types
        },
    }


def _read(path: Path, model_cls):
    return [model_cls.model_validate_json(line) for line in path.open() if line.strip()]


def eval_meva(model: Model, meva_dir: Path, cfg: dict) -> dict:
    """{threshold: MEVA scores}."""
    summary = json.loads((meva_dir / "summary.json").read_text())
    if summary["split"] == "test":
        raise SystemExit("MEVA test pairs are for the final score only, not model selection.")
    pairs = [json.loads(line) for line in (meva_dir / "pairs.jsonl").open()]
    pred: dict[float | None, dict[str, list[OwnershipFrame]]] = defaultdict(dict)
    videos = sorted({p["video_id"] for p in pairs})
    for video in videos:
        for th, frames in model(_read(meva_dir / video / "tracks.jsonl", TracksFrame)).items():
            pred[th][video] = frames
    return {th: {"split": summary["split"], "n_videos": len(videos),
                 **pair_agreement(p, pairs, cfg["max_offset_s"], cfg["meva"]["at"])}
            for th, p in pred.items()}  # fmt: skip


def eval_synthetic(model: Model, cfg: dict, split: str = "val") -> dict:
    """{threshold: synthetic scores} on the val (or test) scenes."""
    from behavior.ownership.synthetic import generate_scene
    from behavior.ownership.synthetic import load_config as load_synthetic

    sc = cfg["synthetic"]
    syn_cfg, indicators = load_synthetic(sc.get("config"))
    seed, n = sc[f"{split}_seed"], sc[f"{split}_n"]
    pred: dict[float | None, list[OwnershipFrame]] = defaultdict(list)
    true = []
    for i in range(n):
        scene = generate_scene(seed, i, syn_cfg, indicators)
        for th, frames in model(scene.tracks).items():
            pred[th] += frames
        true += scene.ownership
    out = {}
    for th, p in pred.items():
        m = owner_metrics(p, true, cfg["max_offset_s"])
        m.pop("stretches")
        out[th] = {"split": split, "seed": seed, "n_scenes": n, **m}
    return out


def tune_score(res: dict, criterion: str) -> float | None:
    """The validation score a threshold is picked by (higher is better). `res` has "meva" and/or
    "synthetic" scores at one threshold."""
    meva = res.get("meva", {})
    parts = {"meva": meva.get("agreement"),
             "meva_bag": meva.get("per_object_type", {}).get("bag", {}).get("agreement"),
             "synthetic": _syn_owner(res.get("synthetic", {}))}  # fmt: skip
    if criterion == "mean":
        vals = [parts[k] for k in ("meva", "synthetic") if parts[k] is not None]
        return sum(vals) / len(vals) if vals else None
    if criterion not in parts:
        raise ValueError(f"tune.criterion must be mean, meva, meva_bag or synthetic: {criterion!r}")
    return parts[criterion]


def _syn_owner(syn: dict) -> float | None:
    """Synthetic owner accuracy on the frames where the object was detected (the ownership model
    alone), falling back to the plain one."""
    v = syn.get("owner_accuracy_detected")
    return v if v is not None else syn.get("owner_accuracy")


def pick_threshold(sweep: dict, criterion: str) -> float | None:
    """The threshold with the best tune_score (ties: the lower threshold)."""
    scored = [(tune_score(r, criterion), th) for th, r in sweep.items()]
    scored = [(s, th) for s, th in scored if s is not None]
    if not scored:
        return None
    return max(scored, key=lambda st: (st[0], -st[1]))[1]


def final_test(a, cfg: dict) -> int:
    """Synthetic test scenes, once, at the validation-picked threshold."""
    val = json.loads(a.synthetic_test.read_text())
    if val["model"] != a.model or val.get("ckpt") != (str(a.ckpt) if a.ckpt else None):
        raise SystemExit(f"{a.synthetic_test} is the result of another model")
    th = val.get("tune", {}).get("best_threshold")
    model = load_model(a.model, a.ckpt, None if th is None else [th])
    scores = eval_synthetic(model, cfg, "test")
    result = {"model": a.model, "git_commit": git_commit(), "config": cfg, "ckpt": val.get("ckpt"),
              "threshold": th, "threshold_from": str(a.synthetic_test),
              "synthetic_test": next(iter(scores.values()))}  # fmt: skip
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="rules | nearest | learned")
    ap.add_argument("--ckpt", type=Path, help="model.pt / model.joblib (--model learned)")
    ap.add_argument("--meva-dir", type=Path, help="meva_pairs output for one split (val)")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--synthetic-test", type=Path, metavar="VAL_RESULT",
                    help="score the synthetic test scenes only, at the threshold this validation "
                    "result picked (final table)")  # fmt: skip
    ap.add_argument("--no-sweep", action="store_true",
                    help="learned models: only inference.min_prob, no threshold sweep")  # fmt: skip
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wandb", action="store_true", help="log to W&B project faceblind-va")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load((CONFIGS / "ownership" / "eval.yaml").read_text())
    if a.synthetic_test:
        return final_test(a, cfg)
    thresholds = None if a.no_sweep else cfg["tune"]["thresholds"]
    model = load_model(a.model, a.ckpt, thresholds)
    result = {"model": a.model, "git_commit": git_commit(), "config": cfg}
    if a.ckpt:
        result["ckpt"] = str(a.ckpt)
    parts = {}
    if a.meva_dir:
        parts["meva"] = eval_meva(model, a.meva_dir, cfg)
    if not a.no_synthetic:
        parts["synthetic"] = eval_synthetic(model, cfg)
    keys = list(next(iter(parts.values())).keys()) if parts else []
    sweep = {th: {part: parts[part][th] for part in parts} for th in keys}
    if keys == [None]:  # no threshold (rules, nearest)
        result.update(sweep[None])
    elif keys:
        crit = cfg["tune"]["criterion"]
        best = pick_threshold(sweep, crit)
        scores = {str(th): tune_score(r, crit) for th, r in sweep.items()}
        result["tune"] = {"criterion": crit, "best_threshold": best, "scores": scores}
        result["sweep"] = {str(th): r for th, r in sweep.items()}
        result.update(sweep[best] if best is not None else {})
    print(json.dumps({k: v for k, v in result.items() if k not in ("config", "sweep")}, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2))
    if a.wandb:
        import wandb

        name = f"ownership-{a.ckpt.parent.name if a.ckpt else a.model}"
        run = wandb.init(project="faceblind-va", job_type="ownership-eval", name=name,
                         config=result)  # fmt: skip
        flat = {}
        for part in ("meva", "synthetic"):
            for k, v in result.get(part, {}).items():
                if isinstance(v, int | float):
                    flat[f"{part}/{k}"] = v
        if "synthetic" in result:
            for k, v in result["synthetic"]["time_to_correct_owner"].items():
                if v is not None:
                    flat[f"synthetic/ttc_{k}"] = v
        run.summary.update(flat)
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
