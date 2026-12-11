"""tracks.jsonl -> ownership.jsonl + events.jsonl.

python -m behavior.run TRACKS --out-dir OUT_DIR [--zones configs/zones/<camera_id>.yaml]
                       [--actions-model best.pt] [--ownership-model model.pt|model.joblib]

Ownership: the rules baseline (behavior/ownership/rules.py, configs/ownership/rules.yaml), or,
with --ownership-model, a learned or classic model from behavior/ownership/train.py / classic.py
(needs the `behavior` extra), run at the owner threshold stored in its config
(`inference.min_prob`, the one picked on validation) unless --ownership-threshold is given.
Events: the config-driven engine (behavior/events/engine.py; person_height_m from
configs/behavior_skeleton.yaml). Without --zones, the zone indicators produce no events. With
--actions-model (needs the `behavior` extra), the keypoint action model scores every person from
the keypoints in tracks.jsonl and its probabilities are added to each event's evidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from behavior.events.engine import run_events
from behavior.events.zones import load_zones
from behavior.ownership.rules import compute_ownership
from contracts.validate import iter_records

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def run(
    tracks_path: Path,
    out_dir: Path,
    zones_path: Path | None = None,
    actions_model: Path | None = None,
    ownership_model: Path | None = None,
    ownership_threshold: float | None = None,
) -> tuple[int, int]:
    cfg = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
    indicators_cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    indicators = indicators_cfg["indicators"]
    ownership_cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
    frames = list(iter_records("tracks", tracks_path))  # validates every line on the way in

    actions = None
    if actions_model is not None:
        from behavior.actions.predict import ActionModel, score_tracks  # torch only when asked

        actions = score_tracks(frames, ActionModel.load(actions_model))

    if ownership_model is None:
        ownership = compute_ownership(frames, ownership_cfg, indicators)
    else:
        ownership = learned_ownership(frames, ownership_model, ownership_cfg, indicators,
                                      ownership_threshold)  # fmt: skip
    zones = load_zones(zones_path)
    events = run_events(frames, ownership, indicators_cfg, cfg, zones, actions)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("ownership", ownership), ("events", events)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(r.model_dump_json() + "\n" for r in records)
    print(f"{len(ownership)} ownership frames, {len(events)} events -> {out_dir}")
    return len(ownership), len(events)


def learned_ownership(
    frames: list, model_path: Path, rules_cfg: dict, indicators: dict, threshold: float | None
) -> list:
    """Ownership from a model.pt (mlp, gru, lstm, transformer) or model.joblib (logreg, gbm)."""
    from behavior.ownership import learned  # torch only when asked

    if model_path.suffix == ".joblib":
        from behavior.ownership import classic

        net, cfg = classic.load(model_path)
    else:
        net, cfg = learned.load_checkpoint(model_path)
    th = cfg["inference"]["min_prob"] if threshold is None else threshold
    return learned.compute_ownership(frames, net, cfg, rules_cfg, indicators, thresholds=[th])[th]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--zones", type=Path, default=None, help="configs/zones/<camera_id>.yaml")
    p.add_argument("--actions-model", type=Path, default=None, help="keypoint model best.pt")
    p.add_argument("--ownership-model", type=Path, default=None,
                   help="model.pt or model.joblib (default: rules)")  # fmt: skip
    p.add_argument("--ownership-threshold", type=float, default=None,
                   help="owner threshold (default: the model's inference.min_prob)")  # fmt: skip
    a = p.parse_args(argv)
    run(a.tracks, a.out_dir, a.zones, a.actions_model, a.ownership_model, a.ownership_threshold)


if __name__ == "__main__":
    main()
