"""Team 1's frozen perception pipeline on the 8 golden event clips -> <clip>/tracks.jsonl (D6).

Team 1 has tracks only for val clips (run 20261212-133f92b). This runs the same code, config and
weights on the golden event clips, so D6 scores Team 2 on real predicted tracks:

- code: a checkout of `team1_commit` (configs/golden_tracks.yaml), called as `python -m
  perception.run` in a subprocess. Team 2 does not import Team 1's package (AGENTS rule 5);
- config: that commit's configs/perception.yaml, checked against the run's sha256. Only the two
  weight paths are replaced (they were paths on Ahmad's laptop); everything else is byte-for-byte
  the same values;
- weights: refused unless both sha256 match the run's detector and re-ID files. No fallback:
  Team 1's code would silently use COCO / stock DINOv2 weights when a path is missing, so this
  script never starts without both files;
- video: MEVA's public S3 copy of each clip (the same lookup as P1's pose extraction), whole clip.

Each tracks.jsonl is validated with the contract and checked for coverage (share of the expected
10 fps frames, largest time gap, keypoints on persons). `run.json` records commit, config hash and
diff, weight hashes, the interpreter's package versions, timings and checks. A clip already done is
kept (resumable); a clip is never silently skipped: a failure stops the run.

    python -m evaluation.team2.golden_tracks --clips team2_golden_events.jsonl.clips.txt \
        --team1-checkout ../team1-133f92b --python ../team1-133f92b/.venv/bin/python \
        --detector-weights checkpoint_best_total.pth --reid-weights model.pth \
        --videos /tmp/meva --out golden_tracks/team1-133f92b
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from contracts.schemas import TracksFrame

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "golden_tracks.yaml"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_weights(paths: dict[str, Path], cfg: dict) -> dict[str, str]:
    """sha256 of each weight file; raises unless every one is the frozen run's file."""
    out = {}
    for name, spec in cfg["weights"].items():
        p = paths.get(name)
        if p is None or not Path(p).is_file():
            raise FileNotFoundError(f"{name} weights missing: {p} (no fallback to other weights)")
        h = sha256(Path(p))
        if h != spec["sha256"]:
            raise ValueError(
                f"{name} weights {p}: sha256 {h[:12]}… is not the frozen {spec['sha256'][:12]}…"
            )
        out[name] = h
    return out


def frozen_config(team1_checkout: Path, paths: dict[str, Path], cfg: dict) -> tuple[dict, list]:
    """Team 1's config at the frozen commit with only the weight paths replaced, and the diff."""
    src = team1_checkout / "configs" / "perception.yaml"
    h = sha256(src)
    if h != cfg["perception_config_sha256"]:
        raise ValueError(f"{src}: sha256 {h[:12]}… is not the frozen config's")
    base = yaml.safe_load(src.read_text(encoding="utf-8"))
    if base["sample_fps"] != cfg["sample_fps"]:
        raise ValueError(f"sample_fps {base['sample_fps']} != {cfg['sample_fps']}")
    new, diff = copy.deepcopy(base), []
    for name, spec in cfg["weights"].items():
        node = new
        for k in spec["key"][:-1]:
            node = node[k]
        diff.append(
            {
                "key": ".".join(spec["key"]),
                "was": node.get(spec["key"][-1]),
                "now": str(paths[name]),
            }
        )
        node[spec["key"][-1]] = str(paths[name])
    return new, diff


def check_checkout(team1_checkout: Path, commit: str) -> str:
    head = subprocess.run(["git", "-C", str(team1_checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    if not head.startswith(commit):
        raise ValueError(f"{team1_checkout} is at {head[:7]}, not Team 1's frozen {commit}")
    dirty = subprocess.run(["git", "-C", str(team1_checkout), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True, text=True,
                           check=True).stdout.strip()  # fmt: skip
    if dirty:
        raise ValueError(f"{team1_checkout} has local changes:\n{dirty}")
    return head


def clip_seconds(clip: str) -> float:
    """Clip length from its name, e.g. 2018-03-07.11-00-00.11-05-00.bus.G331 -> 300 s."""
    a, b = clip.split(".")[1:3]
    s = [sum(int(x) * m for x, m in zip(v.split("-"), (3600, 60, 1), strict=True)) for v in (a, b)]
    return float(s[1] - s[0])


def check_tracks(path: Path, clip: str, cfg: dict) -> dict:
    """Contract-valid, one clip, enough frames, persons carry keypoints. Raises on failure."""
    times, persons, objects, boxes, with_kpts = [], set(), set(), 0, 0
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            rec = TracksFrame.model_validate_json(line)
            if rec.video_id != clip:
                raise ValueError(f"{path}:{n}: video_id {rec.video_id} != {clip}")
            times.append(rec.t)
            for t in rec.tracks:
                (persons if t.cls == "person" else objects).add(t.track_id)
                if t.cls == "person":
                    boxes += 1
                    with_kpts += t.kpts is not None
    expected = math.floor(clip_seconds(clip) * cfg["sample_fps"])
    share = len(times) / expected if expected else 0.0
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    out = {
        "frames": len(times),
        "expected_frames": expected,
        "frame_coverage": round(share, 4),
        "t_first": times[0] if times else None,
        "t_last": times[-1] if times else None,
        "max_gap_s": round(max(gaps), 3) if gaps else None,
        "person_ids": len(persons),
        "object_ids": len(objects),
        "person_boxes": boxes,
        "person_boxes_with_kpts": with_kpts,
    }
    if share < cfg["min_frame_coverage"]:
        raise ValueError(f"{clip}: {len(times)} / {expected} frames ({share:.1%})")
    if times != sorted(times):
        raise ValueError(f"{clip}: frame times are not increasing")
    if boxes and with_kpts != boxes:
        raise ValueError(f"{clip}: {boxes - with_kpts} person boxes without keypoints")
    return out


def run(clips: list[str], team1_checkout: Path, python: str, weights: dict[str, Path],
        videos: Path, out: Path, fetch=None) -> dict:  # fmt: skip
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    head = check_checkout(team1_checkout, cfg["team1_commit"])
    hashes = check_weights(weights, cfg)
    pcfg, diff = frozen_config(team1_checkout, weights, cfg)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "perception.yaml"
    cfg_path.write_text(yaml.safe_dump(pcfg, sort_keys=False), encoding="utf-8")
    versions = subprocess.run([python, "-c", VERSIONS], capture_output=True, text=True,
                              check=True, cwd=team1_checkout).stdout  # fmt: skip
    record_path = out / "run.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"clips": {}}
    record["setup"] = {
        "made_by": "Team 2 (P1) with Team 1's frozen pipeline; not a Team 1 run",
        "team1_commit": head,
        "perception_config_sha256": cfg["perception_config_sha256"],
        "config_changes": diff,
        "weights_sha256": hashes,
        "packages": json.loads(versions),
        "frozen_spec": str(CFG.relative_to(ROOT)),
    }
    if fetch is None:
        from behavior.actions.pose_extract import fetch_video as fetch
    videos.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        dest = out / clip / "tracks.jsonl"
        if dest.exists() and clip in record["clips"]:
            continue
        video = videos / f"{clip}.r13.avi"
        if not video.exists():
            video = fetch(f"{clip}.r13.avi", videos)
        tmp = dest.with_suffix(".jsonl.part")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        cmd = [python, "-m", "perception.run", str(video.resolve()), "--out", str(tmp.resolve())]
        cmd += ["--config", str(cfg_path.resolve()), "--video-id", clip]
        subprocess.run(cmd, cwd=team1_checkout, check=True)
        seconds = time.perf_counter() - t0
        checks = check_tracks(tmp, clip, cfg)
        tmp.replace(dest)
        record["clips"][clip] = {
            "video": video.name,
            "video_sha256": sha256(video),
            "tracks_sha256": sha256(dest),
            "seconds": round(seconds, 1),
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "checks": checks,
        }
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{clip}: {checks['frames']} frames, {checks['person_ids']} persons, "
              f"{checks['object_ids']} objects, {seconds / 60:.1f} min", flush=True)  # fmt: skip
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def verify_delivered(folder: Path, clips: list[str], cfg: dict | None = None) -> dict:
    """Golden tracks Team 1 made and delivered (run.json in Team 1's own format, one
    <clip>/tracks.jsonl per golden event clip). Refuses other detector or re-ID weights, another
    sample rate or a missing or invalid clip; records a commit or config different from the frozen
    run (reported, not hidden). Never edits the delivery."""
    cfg = cfg or yaml.safe_load(CFG.read_text(encoding="utf-8"))
    folder = Path(folder)
    setup = json.loads((folder / "run.json").read_text(encoding="utf-8"))["setup"]
    got = {"detector": setup["detector"]["sha256"], "reid": setup["reid"]["sha256"]}
    for name, spec in cfg["weights"].items():
        if got[name] != spec["sha256"]:
            raise ValueError(
                f"delivered tracks: {name} weights {got[name][:12]} are not the frozen run's"
            )
    if setup["sample_fps"] != cfg["sample_fps"]:
        raise ValueError(
            f"delivered tracks: sample_fps {setup['sample_fps']} != {cfg['sample_fps']}"
        )
    rec = {
        "made_by": "Team 1 (delivered); verified by P1",
        "folder": str(folder),
        "team1_commit": setup["git_commit"],
        "same_commit_as_frozen_val_run": str(setup["git_commit"]).startswith(cfg["team1_commit"]),
        "same_config_as_frozen_val_run": setup["perception_config_sha256"]
        == cfg["perception_config_sha256"],
        "weights_sha256": got,
        "clips": {},
    }
    missing = [c for c in clips if not (folder / c / "tracks.jsonl").is_file()]
    if missing:
        raise ValueError(f"delivered tracks: no tracks.jsonl for {missing}")
    for clip in clips:
        t = folder / clip / "tracks.jsonl"
        rec["clips"][clip] = {"tracks_sha256": sha256(t), "checks": check_tracks(t, clip, cfg)}
    return rec


# Team 1's `perception` extra at the frozen commit (pyproject.toml there), without torch: the
# environment's CUDA torch is reused (--system-site-packages), as Team 1's own notebooks do.
TEAM1_PACKAGES = ["opencv-python-headless>=4.9", "supervision>=0.25", "rfdetr>=1.12",
                  "rtmlib>=0.0.13", "trackers>=2.7", "scipy>=1.11", "onnxruntime-gpu"]  # fmt: skip


def setup_team1(repo: Path, commit: str, dest: Path) -> str:
    """A clean checkout of Team 1's commit in `dest` and a venv with its perception packages;
    returns that venv's python. The checkout is a git worktree of `repo` (no network needed)."""
    import sys

    if not (dest / ".git").exists():
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(dest), commit],
                       check=True)  # fmt: skip
    check_checkout(dest, commit)
    venv = dest.parent / f"{dest.name}-venv"
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True
        )
        subprocess.run([str(py), "-m", "pip", "install", "-q", *TEAM1_PACKAGES], check=True)
        subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-deps", "-e", str(dest)],
                       check=True)  # fmt: skip
    return str(py)


VERSIONS = (
    "import json, importlib.metadata as m\n"
    "names = ['torch', 'torchvision', 'rfdetr', 'rtmlib', 'onnxruntime', 'onnxruntime-gpu',"
    " 'trackers', 'supervision', 'opencv-python-headless']\n"
    "out = {}\n"
    "for n in names:\n"
    "    try: out[n] = m.version(n)\n"
    "    except m.PackageNotFoundError: pass\n"
    "print(json.dumps(out))"
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--clips", type=Path, required=True, help="one golden clip id per line")
    p.add_argument("--team1-checkout", type=Path, required=True)
    p.add_argument("--python", required=True, help="interpreter with Team 1's perception extra")
    p.add_argument("--detector-weights", type=Path, required=True)
    p.add_argument("--reid-weights", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True, help="video cache (downloaded if absent)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from evaluation.team2.golden_audit import golden_event_clips

    clips = [c for c in a.clips.read_text(encoding="utf-8").split() if c]
    if sorted(clips) != sorted(golden_event_clips()):
        raise SystemExit("--clips must list exactly the 8 golden event clips (decision 0008)")
    run(clips, a.team1_checkout, a.python,
        {"detector": a.detector_weights, "reid": a.reid_weights}, a.videos, a.out)  # fmt: skip


if __name__ == "__main__":
    main()
