"""Score an ownership model on MEVA val pairs and on synthetic val scenes: one line of the
rules vs GRU vs transformer table.

    python -m evaluation.team2.ownership_eval --model rules --meva-dir outputs/meva_pairs/val \\
        --out outputs/ownership_eval/rules_val.json [--wandb]

- MEVA (behavior/ownership/meva_pairs.py output): **owner agreement**. MEVA has no owner labels,
  only the people who took part in each object activity. For every (activity, object): is the
  predicted owner, at the last moment of the activity where the object is in the predictions, one
  of its people? Reported overall and per label, with the share of objects that got no owner, and
  the chance level of picking one of the people seen near the activity at random.
  MEVA boxes an object only while an activity happens to it (median track about 1 s), so this tests
  who interacts with the object, not ownership kept over minutes (synthetic scenes test that).
- Synthetic val scenes (exact labels): owner accuracy, state accuracy and time to correct owner
  (evaluation/team2/ownership_metrics.py).

Settings in configs/ownership/eval.yaml. Validation data only: the script refuses a MEVA folder
built from the test split.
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

Model = Callable[[list[TracksFrame]], list[OwnershipFrame]]


def load_model(name: str, ckpt: Path | None = None) -> Model:
    """tracks of one video -> ownership.jsonl records. New models register here.
    "learned": a model.pt from behavior/ownership/train.py (mlp, gru, lstm, transformer) or a
    model.joblib from behavior/ownership/classic.py (logreg, gbm)."""
    indicators = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())["indicators"]
    if name == "rules":
        from behavior.ownership import rules

        cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
        return lambda frames: rules.compute_ownership(frames, cfg, indicators)
    if name == "nearest":  # the skeleton's placeholder, as a floor
        from behavior.ownership import nearest_person

        cfg = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
        return lambda frames: nearest_person.compute_ownership(frames, cfg, indicators)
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
        return lambda frames: learned.compute_ownership(frames, net, cfg, rules_cfg, indicators)
    raise ValueError(f"unknown model {name!r}")


def _group_activities(pairs: list[dict]) -> list[dict]:
    """One entry per (video, activity, object): its people and the people seen near it."""
    groups: dict[tuple, dict] = {}
    for p in pairs:
        g = groups.setdefault(
            (p["video_id"], p["act_id"], p["object_id"]),
            {**{k: p[k] for k in ("video_id", "act_id", "object_id", "label")},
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
    per_label: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # agree, no owner, n
    chance = []
    for g in _group_activities(pairs):
        # MEVA boxes an object only while an activity happens to it, so its track may end before
        # t_end: use the last (or first) predicted frame inside the activity that has the object.
        frs, ts = pred.get(g["video_id"], []), times.get(g["video_id"], [])
        lo = bisect.bisect_left(ts, g["t_start"] - max_offset_s)
        hi = bisect.bisect_right(ts, g["t_end"] + max_offset_s)
        order = range(hi - 1, lo - 1, -1) if at == "end" else range(lo, hi)
        owner = next((o.owner_track_id for j in order for o in frs[j].objects
                      if o.object_track_id == g["object_id"]), None)  # fmt: skip
        c = per_label[g["label"]]
        c[0] += owner in g["persons"]
        c[1] += owner is None
        c[2] += 1
        chance.append(len(g["persons"]) / (len(g["persons"]) + len(g["near"] - g["persons"])))

    def row(agree: int, none: int, n: int) -> dict:
        return {"agreement": round(agree / n, 4), "no_owner": round(none / n, 4), "n": n}

    total = [sum(c[k] for c in per_label.values()) for k in range(3)]
    return {
        "at": at,
        **(row(*total) if total[2] else {"agreement": None, "no_owner": None, "n": 0}),
        "chance": round(sum(chance) / len(chance), 4) if chance else None,
        "per_label": {lab: row(*c) for lab, c in sorted(per_label.items())},
    }


def _read(path: Path, model_cls):
    return [model_cls.model_validate_json(line) for line in path.open() if line.strip()]


def eval_meva(model: Model, meva_dir: Path, cfg: dict) -> dict:
    summary = json.loads((meva_dir / "summary.json").read_text())
    if summary["split"] == "test":
        raise SystemExit("MEVA test pairs are for the final score only, not model selection.")
    pairs = [json.loads(line) for line in (meva_dir / "pairs.jsonl").open()]
    pred = {}
    for video in sorted({p["video_id"] for p in pairs}):
        pred[video] = model(_read(meva_dir / video / "tracks.jsonl", TracksFrame))
    out = pair_agreement(pred, pairs, cfg["max_offset_s"], cfg["meva"]["at"])
    return {"split": summary["split"], "n_videos": len(pred), **out}


def eval_synthetic(model: Model, cfg: dict) -> dict:
    from behavior.ownership.synthetic import generate_scene
    from behavior.ownership.synthetic import load_config as load_synthetic

    syn_cfg, indicators = load_synthetic()
    seed, n = cfg["synthetic"]["val_seed"], cfg["synthetic"]["val_n"]
    pred, true = [], []
    for i in range(n):
        scene = generate_scene(seed, i, syn_cfg, indicators)
        pred += model(scene.tracks)
        true += scene.ownership
    m = owner_metrics(pred, true, cfg["max_offset_s"])
    m.pop("stretches")
    return {"seed": seed, "n_scenes": n, **m}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="rules | nearest | learned")
    ap.add_argument("--ckpt", type=Path, help="model.pt / model.joblib (--model learned)")
    ap.add_argument("--meva-dir", type=Path, help="meva_pairs output for one split (val)")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wandb", action="store_true", help="log to W&B project faceblind-va")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load((CONFIGS / "ownership" / "eval.yaml").read_text())
    model = load_model(a.model, a.ckpt)
    result = {"model": a.model, "git_commit": git_commit(), "config": cfg}
    if a.ckpt:
        result["ckpt"] = str(a.ckpt)
    if a.meva_dir:
        result["meva"] = eval_meva(model, a.meva_dir, cfg)
    if not a.no_synthetic:
        result["synthetic"] = eval_synthetic(model, cfg)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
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
