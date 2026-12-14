"""End to end: video -> tracks -> ownership + events -> annotated video, in one command.

python -m serving.pipeline.run VIDEO --out-dir outputs/clip/ [--start 180 --end 240]
                               [--config configs/perception.yaml] [--zones configs/zones/<cam>.yaml]
                               [--ownership-model rules|model.pt] [--actions-model best.pt]

Writes into --out-dir: tracks.jsonl, ownership.jsonl, events.jsonl, blurred.mp4, annotated.mp4 and
run.json (timings, counts and the exact model files used). Stages talk only through these files, and
every .jsonl is validated against contracts/ before the next stage reads it.

Trained weights are never in git. Each model comes from the command line / config, else
an environment variable (how the server is set up), then the default:
  detector   detector.weights        FACEBLIND_DETECTOR_WEIGHTS   COCO-pretrained RF-DETR
  re-ID      tracking.reid.weights   FACEBLIND_REID_WEIGHTS       Meta's frozen DINOv2
  ownership  --ownership-model       FACEBLIND_OWNERSHIP_MODEL    configs/ownership/pipeline.yaml
  actions    --actions-model         FACEBLIND_ACTIONS_MODEL      none (no action evidence)
run.json records which file (and its SHA-256) each stage really used, so a result can be traced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import yaml

from behavior.run import PIPELINE_CFG, ownership_choice
from behavior.run import run as run_behavior
from contracts.validate import validate_file
from perception.run import DEFAULT_CONFIG
from perception.run import run as run_perception
from serving.pipeline.render import render


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def weights_record(path: str | Path | None, default: str) -> dict:
    """{"file", "sha256"} for a weights file, or {"file": None, "default": ...} when none is set."""
    if not path:
        return {"file": None, "default": default}
    return {"file": str(path), "sha256": sha256(path)}


def resolve_models(
    cfg: dict, ownership_model: str | Path | None, actions_model: str | Path | None
) -> tuple[dict, dict, Path | None]:
    """Fill the config's weights from the environment where the config leaves them empty.

    Returns (models record for run.json, ownership arguments for behavior.run, actions model)."""
    det, reid = cfg["detector"], cfg["tracking"].get("reid", {})
    det["weights"] = det.get("weights") or os.environ.get("FACEBLIND_DETECTOR_WEIGHTS") or None
    reid["weights"] = reid.get("weights") or os.environ.get("FACEBLIND_REID_WEIGHTS") or None
    env_own = os.environ.get("FACEBLIND_OWNERSHIP_MODEL") or None
    min_prob = hold = None
    if ownership_model is None and env_own:
        # the server's copy of pipeline.yaml's model: keep pipeline.yaml's threshold and hold
        ownership_model = env_own
        if env_own != "rules":
            pc = yaml.safe_load(PIPELINE_CFG.read_text())
            min_prob, hold = pc.get("min_prob"), pc.get("switch_hold_s")
    actions_model = actions_model or os.environ.get("FACEBLIND_ACTIONS_MODEL") or None
    actions_model = Path(actions_model) if actions_model else None

    own_path, min_prob, hold = ownership_choice(ownership_model, min_prob, hold)
    own = weights_record(own_path, "rules")
    if own_path is not None:
        own |= {"min_prob": min_prob, "switch_hold_s": hold}
    uses_reid = reid.get("enabled") or cfg["tracking"].get("stitch", {}).get("enabled")
    models = {
        "detector": weights_record(det["weights"], f"COCO-pretrained RF-DETR {det['model']}"),
        "reid": weights_record(reid["weights"], f"frozen {reid.get('model')}")
        if uses_reid
        else {"file": None, "default": "off"},
        "ownership": own,
        "actions": weights_record(actions_model, "none"),
    }
    # behavior.run takes "rules" or a path; None would re-read pipeline.yaml (already resolved here)
    own_args = {"ownership_model": "rules" if own_path is None else own_path,
                "ownership_threshold": min_prob, "ownership_switch_hold_s": hold}  # fmt: skip
    return models, own_args, actions_model


def run(
    video: Path,
    out_dir: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    config: Path = DEFAULT_CONFIG,
    zones: Path | None = None,
    ownership_model: str | Path | None = None,
    actions_model: str | Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(config.read_text())
    models, own_args, actions_model = resolve_models(cfg, ownership_model, actions_model)
    for stage, m in models.items():
        print(f"{stage}: {m['file'] or m['default']}")
    times, t = {}, time.perf_counter()

    frames = run_perception(
        video, out_dir / "tracks.jsonl", cfg, start_s=start_s, end_s=end_s,
        blurred_video=out_dir / "blurred.mp4",
    )  # fmt: skip
    validate_file("tracks", out_dir / "tracks.jsonl")
    times["perception_s"], t = time.perf_counter() - t, time.perf_counter()

    _, n_events = run_behavior(
        out_dir / "tracks.jsonl", out_dir, zones_path=zones, actions_model=actions_model,
        **own_args,
    )  # fmt: skip
    validate_file("ownership", out_dir / "ownership.jsonl")
    validate_file("events", out_dir / "events.jsonl")
    times["behavior_s"], t = time.perf_counter() - t, time.perf_counter()

    render(
        out_dir / "blurred.mp4",
        out_dir,
        out_dir / "annotated.mp4",
        gap_s=cfg["tracking"]["lost_track_seconds"],
    )
    times["render_s"] = time.perf_counter() - t

    total = sum(times.values())
    summary = {
        "video": str(video),
        "start_s": start_s,
        "end_s": end_s,
        "git_commit": git_commit(),
        "perception_config": str(config),
        "zones": str(zones) if zones else None,
        "models": models,
        "frames": frames,
        "events": n_events,
        **{k: round(v, 1) for k, v in times.items()},
        "fps": round(frames / total, 2) if total else None,
    }
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--end", type=float, help="seconds")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="perception config")
    p.add_argument("--zones", type=Path, help="configs/zones/<camera_id>.yaml")
    p.add_argument("--ownership-model", help="rules, or a .pt / .joblib model")
    p.add_argument("--actions-model", type=Path, help="Team 2 keypoint action model best.pt")
    a = p.parse_args(argv)
    run(a.video, a.out_dir, a.start, a.end, a.config, a.zones, a.ownership_model,
        a.actions_model)  # fmt: skip


if __name__ == "__main__":
    main()
