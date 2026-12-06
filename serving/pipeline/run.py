"""End to end: video -> tracks -> ownership + events -> annotated video, in one command.

python -m serving.pipeline.run VIDEO --out-dir outputs/clip/ [--start 180 --end 240]
                               [--config configs/perception.yaml]

Writes into --out-dir: tracks.jsonl, ownership.jsonl, events.jsonl, blurred.mp4, annotated.mp4 and
run.json (timings and counts). Stages talk only through these files, and every .jsonl is
validated against contracts/ before the next stage reads it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import yaml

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


def run(
    video: Path,
    out_dir: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    config: Path = DEFAULT_CONFIG,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(config.read_text())
    times, t = {}, time.perf_counter()

    frames = run_perception(
        video, out_dir / "tracks.jsonl", cfg, start_s=start_s, end_s=end_s,
        blurred_video=out_dir / "blurred.mp4",
    )  # fmt: skip
    validate_file("tracks", out_dir / "tracks.jsonl")
    times["perception_s"], t = time.perf_counter() - t, time.perf_counter()

    _, n_events = run_behavior(out_dir / "tracks.jsonl", out_dir)
    validate_file("ownership", out_dir / "ownership.jsonl")
    validate_file("events", out_dir / "events.jsonl")
    times["behavior_s"], t = time.perf_counter() - t, time.perf_counter()

    render(out_dir / "blurred.mp4", out_dir, out_dir / "annotated.mp4")
    times["render_s"] = time.perf_counter() - t

    total = sum(times.values())
    summary = {
        "video": str(video),
        "start_s": start_s,
        "end_s": end_s,
        "git_commit": git_commit(),
        "perception_config": str(config),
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
    a = p.parse_args(argv)
    run(a.video, a.out_dir, a.start, a.end, a.config)


if __name__ == "__main__":
    main()
