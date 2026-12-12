"""Team 1 -> Team 2 hand-off: tracks.jsonl for a list of whole clips, in the agreed layout.

python -m serving.pipeline.tracks_batch --out-root $DATA_ROOT/tracks/team1/<run_tag> --split val \\
    VIDEO [VIDEO ...] [--config configs/perception.yaml]

Writes <out-root>/<split>/<clip id>/tracks.jsonl (clip id = file name without .r13.avi, as
perception.run names it) and <out-root>/run.json: git commit, the perception config (text and
SHA-256), sample rate, and the detector / re-ID weights (file and SHA-256), so every split of one
run tag is traceable to the same frozen setup. Layout and rules:
docs/integration/team2-required-tracks.md.

Whole clips only (no --start / --end): event timers need what happened before an event. A clip whose
tracks.jsonl already exists and validates is skipped, so an interrupted batch can be restarted. A
second split (e.g. golden) under the same run tag must use the same commit, config and weights: the
batch refuses otherwise.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from contracts.validate import validate_file
from perception.run import DEFAULT_CONFIG
from perception.run import run as run_perception
from serving.pipeline.run import git_commit, resolve_models


def clip_id(video: Path) -> str:
    return video.name.split(".r13")[0].removesuffix(video.suffix)


def setup_record(config: Path) -> dict:
    """What must stay identical across splits of one run tag."""
    text = config.read_text()
    cfg = yaml.safe_load(text)
    models, _, _ = resolve_models(cfg, "rules", None)
    return {
        "git_commit": git_commit(),
        "perception_config": str(config),
        "perception_config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "sample_fps": cfg["sample_fps"],
        "detector": models["detector"],
        "reid": models["reid"],
        "config": cfg,
    }


def check_same_setup(run_json: Path, setup: dict) -> dict:
    """Load run.json, or start it; refuse a different setup under the same run tag."""
    if not run_json.exists():
        return {"setup": setup, "clips": {}}
    record = json.loads(run_json.read_text())
    keys = ("git_commit", "perception_config_sha256", "detector", "reid")
    diff = [k for k in keys if record["setup"].get(k) != setup.get(k)]
    if diff:
        raise SystemExit(f"{run_json} was made with another setup ({', '.join(diff)} differ): "
                         "use a new run tag")  # fmt: skip
    return record


def already_done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        validate_file("tracks", path)
    except Exception:  # half-written by an interrupted run: redo it
        return False
    return True


def run_batch(
    videos: list[Path], out_root: Path, split: str, config: Path = DEFAULT_CONFIG
) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    run_json = out_root / "run.json"
    setup = setup_record(config)
    record = check_same_setup(run_json, setup)
    for video in videos:
        cid = clip_id(video)
        out = out_root / split / cid / "tracks.jsonl"
        if already_done(out):
            print(f"{cid}: done before, skipped")
            continue
        cfg = copy.deepcopy(setup["config"])  # weights already resolved, identical for every clip
        t0 = time.perf_counter()
        frames = run_perception(video, out, cfg, video_id=cid)
        validate_file("tracks", out)
        record["clips"][f"{split}/{cid}"] = {
            "video": video.name,
            "frames": frames,
            "seconds": round(time.perf_counter() - t0, 1),
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        run_json.write_text(json.dumps(record, indent=2) + "\n")  # after each clip: resumable
    run_json.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--out-root", type=Path, required=True, help=".../tracks/team1/<run_tag>")
    p.add_argument("--split", required=True, help="val or golden (separate folders)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    a = p.parse_args(argv)
    run_batch(a.videos, a.out_root, a.split, a.config)


if __name__ == "__main__":
    main()
