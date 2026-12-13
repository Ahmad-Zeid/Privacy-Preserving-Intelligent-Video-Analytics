"""tracks.jsonl -> ownership.jsonl + events.jsonl.

python -m behavior.run TRACKS --out-dir OUT_DIR [--zones configs/zones/<camera_id>.yaml]
                       [--actions-model best.pt]
                       [--ownership-model rules|model.pt|model.joblib]
                       [--ownership-threshold P] [--ownership-switch-hold S]
                       [--rgb-scores rgb_scores.jsonl [--fusion-run W32-s0]]

Ownership: by default the model in configs/ownership/pipeline.yaml (the pair transformer, with the
owner threshold and switch hold picked on validation), run by behavior/ownership/learned.py with the
pair features of configs/ownership/rules.yaml. If that checkpoint or torch (the `behavior` extra) is
missing, it warns and uses the rules baseline (behavior/ownership/rules.py) instead.
--ownership-model rules forces the rules; a .pt / .joblib path runs that trained model (MLP / GRU /
LSTM / transformer checkpoint, or a classic model) and fails if it cannot be loaded.
--ownership-threshold and --ownership-switch-hold replace the threshold and hold (for the config's
model, its values; for a model given by path, the ones stored in its checkpoint).
Events: the config-driven engine (behavior/events/engine.py; person_height_m from
configs/behavior_skeleton.yaml). Without --zones, the zone indicators produce no events. With
--actions-model (needs the `behavior` extra), the keypoint action model scores every person from
the keypoints in tracks.jsonl and its probabilities are added to each event's evidence. With
--rgb-scores (P2's RGB model's per-person scores, JSONL; behavior/actions/fusion.py), those are
late-fused with the keypoint scores at the weight frozen on val for --fusion-run in
configs/actions/p1_final.yaml (refused while no weight is frozen).
"""

from __future__ import annotations

import argparse
import copy
import warnings
from pathlib import Path
from typing import Any

import yaml

from behavior.events.engine import run_events
from behavior.events.zones import load_zones
from behavior.ownership.rules import compute_ownership
from contracts.schemas import OwnershipFrame, TracksFrame
from contracts.validate import iter_records

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PIPELINE_CFG = CONFIGS / "ownership" / "pipeline.yaml"


def learned_ownership(
    frames: list[TracksFrame],
    model_path: Path,
    rules_cfg: dict[str, Any],
    indicators: dict[str, Any],
    min_prob: float | None = None,
    switch_hold_s: float | None = None,
) -> list[OwnershipFrame]:
    """Ownership from a trained model; `min_prob` / `switch_hold_s` replace the checkpoint's
    inference settings."""
    from behavior.ownership import learned  # torch only when asked

    scorer, cfg = learned.load_scorer(model_path)
    cfg = copy.deepcopy(cfg)
    if min_prob is not None:
        cfg["inference"]["min_prob"] = float(min_prob)
    if switch_hold_s is not None:
        cfg["inference"]["switch_hold_s"] = float(switch_hold_s)
    return learned.compute_ownership(frames, scorer, cfg, rules_cfg, indicators)


def fused_actions(keypoint: dict | None, rgb_path: Path, run: str | None) -> dict:
    """Keypoint scores late-fused with P2's RGB scores at the weight frozen on val."""
    from behavior.actions import fusion

    if keypoint is None:
        raise ValueError("--rgb-scores needs --actions-model (late fusion of the two models)")
    final = yaml.safe_load((CONFIGS / "actions" / "p1_final.yaml").read_text())
    run = run or final["selected"]["runs"][0]
    w = fusion.pipeline_weight(final, run)
    tol = 0.5 * yaml.safe_load((CONFIGS / "actions" / "stgcn_pose.yaml").read_text())[
        "inference"]["stride_s"]  # fmt: skip
    return fusion.fuse_action_scores(keypoint, fusion.read_action_scores(rgb_path), w, tol)


def ownership_choice(
    model: Path | str | None,
    min_prob: float | None,
    switch_hold_s: float | None,
    pipeline_cfg: Path = PIPELINE_CFG,
) -> tuple[Path | None, float | None, float | None]:
    """(model path or None for the rules, threshold, hold). `model` None = pipeline.yaml's model,
    with its settings unless given; falls back to the rules with a warning if it cannot run."""
    if model is None:
        pc = yaml.safe_load(Path(pipeline_cfg).read_text())
        model = pc["model"]
        min_prob = pc.get("min_prob") if min_prob is None else min_prob
        switch_hold_s = pc.get("switch_hold_s") if switch_hold_s is None else switch_hold_s
        if str(model) != "rules":
            path = Path(model) if Path(model).is_absolute() else CONFIGS.parent / model
            problem = None if path.exists() else f"{path} not found"
            if problem is None and path.suffix != ".joblib":
                try:
                    import torch  # noqa: F401
                except ImportError:
                    problem = "torch is not installed (behavior extra)"
            if problem:
                warnings.warn(f"ownership model from {pipeline_cfg}: {problem}; using the rules",
                              stacklevel=2)  # fmt: skip
                return None, None, None
            return path, min_prob, switch_hold_s
    if str(model) == "rules":
        if min_prob is not None or switch_hold_s is not None:
            raise ValueError("the rules have no owner threshold or switch hold")
        return None, None, None
    return Path(model), min_prob, switch_hold_s


def run(
    tracks_path: Path,
    out_dir: Path,
    zones_path: Path | None = None,
    actions_model: Path | None = None,
    ownership_model: Path | str | None = None,
    ownership_threshold: float | None = None,
    ownership_switch_hold_s: float | None = None,
    pipeline_cfg: Path = PIPELINE_CFG,
    rgb_scores: Path | None = None,
    fusion_run: str | None = None,
) -> tuple[int, int]:
    """`ownership_model`: None = configs/ownership/pipeline.yaml, "rules", or a model path."""
    model_path, min_prob, hold = ownership_choice(
        ownership_model, ownership_threshold, ownership_switch_hold_s, pipeline_cfg
    )
    cfg = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
    indicators_cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    indicators = indicators_cfg["indicators"]
    ownership_cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
    frames = list(iter_records("tracks", tracks_path))  # validates every line on the way in

    actions = None
    if actions_model is not None:
        from behavior.actions.predict import ActionModel, score_tracks  # torch only when asked

        actions = score_tracks(frames, ActionModel.load(actions_model))
    if rgb_scores is not None:
        actions = fused_actions(actions, rgb_scores, fusion_run)

    if model_path is None:
        ownership = compute_ownership(frames, ownership_cfg, indicators)
    else:
        ownership = learned_ownership(frames, model_path, ownership_cfg, indicators, min_prob, hold)
    zones = load_zones(zones_path)
    events = run_events(frames, ownership, indicators_cfg, cfg, zones, actions)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("ownership", ownership), ("events", events)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(r.model_dump_json() + "\n" for r in records)
    model = "rules" if model_path is None else f"{model_path}, min_prob {min_prob}, hold {hold}"
    print(f"{len(ownership)} ownership frames ({model}), {len(events)} events -> {out_dir}")
    return len(ownership), len(events)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--zones", type=Path, default=None, help="configs/zones/<camera_id>.yaml")
    p.add_argument("--actions-model", type=Path, default=None, help="keypoint model best.pt")
    p.add_argument("--ownership-model", default=None,
                   help="rules, or a .pt / .joblib model (default: pipeline.yaml)")  # fmt: skip
    p.add_argument("--ownership-threshold", type=float, default=None,
                   help="owner threshold (default: pipeline.yaml or the checkpoint)")  # fmt: skip
    p.add_argument("--ownership-switch-hold", type=float, default=None,
                   help="owner switch hold, s (default: pipeline.yaml or checkpoint)")  # fmt: skip
    p.add_argument("--rgb-scores", type=Path, default=None,
                   help="P2 per-person RGB scores (JSONL) to fuse")  # fmt: skip
    p.add_argument("--fusion-run", default=None,
                   help="frozen weight of this run (default: first)")  # fmt: skip
    a = p.parse_args(argv)
    if a.ownership_model == "rules" and (
        a.ownership_threshold is not None or a.ownership_switch_hold is not None
    ):
        p.error("the rules have no owner threshold or switch hold")
    run(a.tracks, a.out_dir, a.zones, a.actions_model, a.ownership_model, a.ownership_threshold,
        a.ownership_switch_hold, rgb_scores=a.rgb_scores, fusion_run=a.fusion_run)  # fmt: skip


if __name__ == "__main__":
    main()
