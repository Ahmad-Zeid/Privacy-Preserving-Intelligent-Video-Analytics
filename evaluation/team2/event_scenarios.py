"""Synthetic functional check of the seven event indicators under each ownership source.

    python -m evaluation.team2.event_scenarios --n 20 --out outputs/event_scenarios/val.json \\
        [--model outputs/ownership_models/transformer-s0/model.pt]

Scenes come from behavior/ownership/synthetic.py with the settings and validation seed of
configs/ownership/eval.yaml (never its test seed), one owner story per scene plus one bystander,
in the zones of configs/zones/synthetic_scenes.yaml. Each story kind gets `--n` scenes;
`long_stay` is a drop_stay with a stay of `--long-stay-s`, so that loitering can fire.

For every scene the event engine runs three times, on the same tracks:
- oracle: the scene's true ownership (from the script, not from any rule);
- rules: behavior/ownership/rules.py;
- model: the learned ownership of configs/ownership/pipeline.yaml (threshold and switch hold
  from there), or --model.
The oracle events are the reference: rules and model events are scored against them per indicator
(evaluation/team2/score.py, same tolerance as everywhere). This measures how much each ownership
source changes the events, with the engine held fixed. It is a synthetic functional test, not a
real-data result: the scenes are scripted and the zone indicators do not depend on ownership.
Each story's events under the oracle are also listed, to read what the engine does in that story.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from behavior.events.engine import run_events
from behavior.events.zones import load_zones
from behavior.ownership import rules, synthetic
from behavior.run import PIPELINE_CFG, learned_ownership
from evaluation.team2.score import git_commit, score

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
# the generator settings the ownership models are validated on (closer to real tracks)
SYN_CFG = (
    ROOT / yaml.safe_load((CONFIGS / "ownership" / "eval.yaml").read_text())["synthetic"]["config"]
)
STORIES = ["carry_through", "drop_stay", "drop_leave", "drop_return", "drop_step_away",
           "handoff", "taken_by_stranger", "long_stay"]  # fmt: skip


def scenes(n: int, seed: int, long_stay_s: float):
    """`n` scenes per story kind, each one story and one bystander. Same (n, seed) = same scenes."""
    syn, ind = synthetic.load_config(SYN_CFG)
    long_cfg = copy.deepcopy(syn)
    long_cfg["scene"]["stay_s"] = [long_stay_s, long_stay_s + 10.0]
    for k, kind in enumerate(STORIES):
        cfg, story = (long_cfg, "drop_stay") if kind == "long_stay" else (syn, kind)
        for i in range(n):
            yield kind, synthetic.generate_scene(seed, 1000 * k + i, cfg, ind, stories=[story],
                                                 n_bystanders=1)  # fmt: skip


def run(
    n: int,
    model: Path | None,
    min_prob: float,
    hold_s: float,
    long_stay_s: float,
    zones_path: Path = CONFIGS / "zones" / "synthetic_scenes.yaml",
) -> dict:
    """Events per ownership source on the scenes; `model` None runs the oracle and rules only."""
    indicators_cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    ind = indicators_cfg["indicators"]
    skel = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
    rules_cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
    seed = yaml.safe_load((CONFIGS / "ownership" / "eval.yaml").read_text())["synthetic"][
        "val_seed"
    ]
    zones = load_zones(zones_path)
    sources = ["oracle", "rules"] + ([] if model is None else ["model"])
    events: dict[str, list] = {k: [] for k in sources}
    per_story: dict[str, Counter] = defaultdict(Counter)
    n_scenes = Counter()
    for kind, s in scenes(n, seed, long_stay_s):
        own = {"oracle": s.ownership, "rules": rules.compute_ownership(s.tracks, rules_cfg, ind)}
        if model is not None:
            own["model"] = learned_ownership(s.tracks, model, rules_cfg, ind, min_prob, hold_s)
        for name, o in own.items():
            ev = run_events(s.tracks, o, indicators_cfg, skel, zones)
            events[name] += ev
            per_story[f"{kind}/{name}"].update({e.type for e in ev})  # scenes with >= 1 event
        n_scenes[kind] += 1
    return {
        "commit": git_commit(),
        "seed": seed,
        "scenes_per_story": dict(n_scenes),
        "model": None if model is None else str(model),
        "min_prob": min_prob,
        "switch_hold_s": hold_s,
        "long_stay_s": long_stay_s,
        "events": {k: len(v) for k, v in events.items()},
        "scenes_with_event": {k: dict(v) for k, v in sorted(per_story.items())},
        "vs_oracle": {
            name: score(events["oracle"], events[name], indicators_cfg)["events"]
            for name in sources[1:]
        },
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=20, help="scenes per story kind")
    p.add_argument("--model", type=Path, default=None, help="default: pipeline.yaml's model")
    p.add_argument("--long-stay-s", type=float, default=70.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    pc = yaml.safe_load(PIPELINE_CFG.read_text())
    model = a.model or ROOT / pc["model"]
    if not model.exists():
        raise SystemExit(f"{model} not found (see docs/results/team2-ownership.md section 7)")
    res = run(a.n, model, pc["min_prob"], pc["switch_hold_s"], a.long_stay_s)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for name, r in res["vs_oracle"].items():
        print(f"\n{name} vs oracle ownership:")
        for t, c in r["per_type"].items():
            print(f"  {t:24s} tp {c['tp']:4d} fp {c['fp']:4d} fn {c['fn']:4d} f1 {c['f1']}")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
