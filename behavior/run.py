"""tracks.jsonl -> ownership.jsonl + events.jsonl.

python -m behavior.run TRACKS --out-dir OUT_DIR [--zones configs/zones/<camera_id>.yaml]
                       [--actions-model best.pt]

Ownership: the rules baseline (behavior/ownership/rules.py, configs/ownership/rules.yaml).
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

    ownership = compute_ownership(frames, ownership_cfg, indicators)
    zones = load_zones(zones_path)
    events = run_events(frames, ownership, indicators_cfg, cfg, zones, actions)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("ownership", ownership), ("events", events)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(r.model_dump_json() + "\n" for r in records)
    print(f"{len(ownership)} ownership frames, {len(events)} events -> {out_dir}")
    return len(ownership), len(events)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--zones", type=Path, default=None, help="configs/zones/<camera_id>.yaml")
    p.add_argument("--actions-model", type=Path, default=None, help="keypoint model best.pt")
    a = p.parse_args(argv)
    run(a.tracks, a.out_dir, a.zones, a.actions_model)


if __name__ == "__main__":
    main()
