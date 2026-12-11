"""Selective pose-cache migration between manifest versions (P1 audit C1/C2, gate G4).

python -m behavior.actions.pose_migrate NEW_MANIFEST --old-dir OLD --new-dir NEW [--splits ...]

A pose `.npz` depends on its extraction inputs: the video, the sampled frames, the person box in
each frame (the crop RTMPose sees), and the pose model. For every row of the new manifest, the old
file is reused only if ALL of these are identical, checked per window:

  video, frames (same indices), person_boxes (exactly equal, missing in the same frames),
  pose_model (the old file's and the current configs/perception.yaml model), label, split,
  activity span (activity_t times the old file's own fps equals the new `activity_span`).

A reused file is rewritten into NEW with the old times, kpts and person_boxes, byte-for-byte equal
arrays, and the NEW manifest's object_candidates and object_source (v2 removes other people's boxes
from the object candidates; candidates are not an extraction input). Every other row gets no
file, and `pose_extract.extract(NEW_MANIFEST, out_dir=NEW)` then extracts exactly those (it skips
existing files). OLD is only read, never written; NEW must be a different folder. Each decision and
its reason goes to `<NEW>/migration_log.json`; `verify` re-checks a finished folder independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from behavior.actions.pose_extract import _boxes, _candidates, perception_cfg, read_manifest

LOG = "migration_log.json"


def current_pose_model() -> str:
    return perception_cfg()["privacy"]["pose_model"].rsplit("/", 1)[-1]


def _fps(z) -> float | None:
    """The source fps the old file was written with (frames / times)."""
    f, t = np.asarray(z["frames"], float), np.asarray(z["times"], float)
    ok = t > 0
    return float(np.median(f[ok] / t[ok])) if ok.any() else None


def identity_diff(z, row: dict, pose_model: str) -> list[str]:
    """Extraction inputs that differ between an old .npz (`z`, a mapping) and a new manifest row;
    empty = same inputs, so the old keypoints are exactly what extraction would produce now."""
    diff = []
    if str(z["video"]) != row["video"]:
        diff.append("video")
    if list(np.asarray(z["frames"]).tolist()) != list(row["frames"]):
        diff.append("frames")
    else:
        old, new = np.asarray(z["person_boxes"], np.float32), _boxes(row["person_boxes"])
        if old.shape != new.shape or not np.array_equal(old, new, equal_nan=True):
            diff.append("person_boxes")
    if str(z["pose_model"]) != pose_model:
        diff.append("pose_model")
    if str(z["label"]) != row["label"]:
        diff.append("label")
    if str(z["split"]) != row["split"]:
        diff.append("split")
    span, at = row.get("activity_span"), np.asarray(z["activity_t"], float)
    fps = _fps(z)
    if span is None:
        if np.isfinite(at).any():
            diff.append("activity_span")
    elif fps is None or not np.allclose(at * fps, span, atol=0.5):
        diff.append("activity_span")
    return diff


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate(
    manifest: str | Path,
    old_dir: str | Path,
    new_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val"),
    pose_model: str | None = None,
) -> dict:
    """Reuse old pose files whose extraction inputs are identical; log everything (module doc)."""
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    if old_dir.resolve() == new_dir.resolve():
        raise ValueError("new_dir must differ from old_dir: versions are kept apart")
    pose_model = pose_model or current_pose_model()
    rows = [r for r in read_manifest(manifest) if r["split"] in splits]
    new_dir.mkdir(parents=True, exist_ok=True)
    decisions: dict[str, dict] = {}
    previous = _previous(new_dir)
    for r in rows:
        sid = r["sample_id"]
        dst, src = new_dir / f"{sid}.npz", old_dir / f"{sid}.npz"
        if dst.exists():
            decisions[sid] = previous.get(sid) or {"action": "present", "reason": "in new_dir"}
            continue
        if not src.exists():
            decisions[sid] = {"action": "extract", "reason": ["no_old_file"]}
            continue
        with np.load(src, allow_pickle=False) as z:
            diff = identity_diff(z, r, pose_model)
            if diff:
                decisions[sid] = {"action": "extract", "reason": diff}
                continue
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                times=z["times"],
                kpts=z["kpts"],
                person_boxes=z["person_boxes"],
                object_candidates=_candidates(r["object_candidates"]),
                frames=z["frames"],
                label=z["label"],
                split=z["split"],
                video=z["video"],
                object_source=r["object_source"],
                pose_model=z["pose_model"],
                activity_t=z["activity_t"],
            )
        tmp.replace(dst)
        decisions[sid] = {"action": "reused", "from": str(src), "old_sha256": _sha(src)}
    counts = Counter(d["action"] for d in decisions.values())
    reasons = Counter(
        k for d in decisions.values() if d["action"] == "extract" for k in d["reason"]
    )
    log = {
        "manifest": str(manifest),
        "old_dir": str(old_dir),
        "new_dir": str(new_dir),
        "splits": list(splits),
        "pose_model": pose_model,
        "counts": dict(counts),
        "extract_reasons": dict(reasons),
        "windows": decisions,
    }
    (new_dir / LOG).write_text(json.dumps(log, indent=0))
    return {k: v for k, v in log.items() if k != "windows"}


def _previous(new_dir: Path) -> dict:
    p = new_dir / LOG
    return json.loads(p.read_text())["windows"] if p.exists() else {}


def verify(
    manifest: str | Path,
    new_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val"),
    pose_model: str | None = None,
) -> dict:
    """Independent check of a finished folder: one file per manifest row of `splits`, no extra
    files, every file's extraction inputs equal to its row, candidates equal to the row's."""
    pose_model = pose_model or current_pose_model()
    rows = {r["sample_id"]: r for r in read_manifest(manifest) if r["split"] in splits}
    files = {p.stem: p for p in Path(new_dir).glob("*.npz")}
    bad: dict[str, list[str]] = {}
    for sid in sorted(set(rows) & set(files)):
        r = rows[sid]
        with np.load(files[sid], allow_pickle=False) as z:
            diff = identity_diff(z, r, pose_model)
            cand = _candidates(r["object_candidates"])
            if z["object_candidates"].shape != cand.shape or not np.array_equal(
                z["object_candidates"], cand, equal_nan=True
            ):
                diff.append("object_candidates")
            if z["kpts"].shape != (len(r["frames"]), 17, 3):
                diff.append("kpts_shape")
        if diff:
            bad[sid] = diff
    missing, extra = sorted(set(rows) - set(files)), sorted(set(files) - set(rows))
    return {
        "ok": not (bad or missing or extra),
        "rows": len(rows),
        "files": len(files),
        "missing": missing[:20],
        "n_missing": len(missing),
        "extra": extra[:20],
        "n_extra": len(extra),
        "mismatched": dict(list(bad.items())[:20]),
        "n_mismatched": len(bad),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--old-dir", type=Path, required=True)
    p.add_argument("--new-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    a = p.parse_args(argv)
    print(json.dumps(migrate(a.manifest, a.old_dir, a.new_dir, tuple(a.splits)), indent=1))


if __name__ == "__main__":
    main()
