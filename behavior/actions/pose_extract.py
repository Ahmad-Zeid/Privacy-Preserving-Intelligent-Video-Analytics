"""MEVA track windows -> RTMPose keypoints, one .npz per sample (run once on Colab/Kaggle).

python -m behavior.actions.pose_extract MANIFEST --data-root $DATA_ROOT --out-dir $DATA_ROOT/poses

MANIFEST (JSON Lines, written by P2's MEVA clip dataset), one person-centred sample per line:

    {"sample_id": "<unique id>",
     "video": "meva/<relative path>.avi",          # under --data-root
     "split": "train" | "val" | "test",             # P2's frozen split
     "label": "pick_up",                            # a class of configs/actions/*.yaml
     "frames": [3120, 3123, ...],                   # frame indices at ~10 fps (Team 1's rate)
     "person_boxes": [[x1, y1, x2, y2] | null, ...],  # the actor's box per frame, video pixels
     "object_candidates": [[[x1, y1, x2, y2], ...], ...],  # per frame: ALL object boxes present
     "object_source": "detector" | "gt_all_objects" | "none"}

LEAKAGE RULE: `object_candidates` must list every object in the frame from a source that does not
know the label. Do NOT pass only "the object of this activity" (that tells the model the answer).
The Pose + Object model then picks the nearest candidate with the same rule as in deployment
(windows.select_object). Rows with an `object_boxes` field (label-linked, the old format) are
refused. `gt_all_objects` (MEVA's annotated objects) is still partly label-linked, because MEVA
boxes objects mostly when they take part in an activity. Results with it are reported as
"GT-object assisted", and only `detector` results count as deployment results.

Pose runs on the raw MEVA frame with the given person box, with the same RTMPose model and input
size as Team 1 (configs/perception.yaml `privacy`). Only keypoints and boxes are saved, never
pixels. Timestamps come from the video's own fps, so training windows use the same time grid as
deployment.
Existing .npz files are skipped (resume after a Colab disconnect).
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
OBJECT_SOURCES = {"detector", "gt_all_objects", "none"}

# frame (H, W, 3 BGR), person box [x1, y1, x2, y2] -> (17, 3) [x, y, score]
PoseFn = Callable[[np.ndarray, list[float]], np.ndarray]


def perception_cfg(path: Path = CONFIGS / "perception.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def rtmpose_fn(device: str = "cpu") -> PoseFn:
    from rtmlib import RTMPose

    cfg = perception_cfg()["privacy"]
    model = RTMPose(
        cfg["pose_model"],
        model_input_size=tuple(cfg["pose_input_size"]),
        backend="onnxruntime",
        device=device,
    )

    def pose(frame: np.ndarray, box: list[float]) -> np.ndarray:
        kpts, scores = model(frame, bboxes=[box])
        return np.concatenate([kpts[0], scores[0][:, None]], axis=1).astype(np.float32)

    return pose


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        if "object_boxes" in r:
            raise ValueError(
                f"{r['sample_id']}: `object_boxes` (the activity's own object) leaks the label; "
                "provide `object_candidates` (all objects in each frame) instead"
            )
        if r.get("object_source") not in OBJECT_SOURCES:
            raise ValueError(f"{r['sample_id']}: object_source must be one of {OBJECT_SOURCES}")
        n = len(r["frames"])
        if len(r["person_boxes"]) != n or len(r["object_candidates"]) != n:
            raise ValueError(f"{r['sample_id']}: frames, person_boxes, object_candidates differ")
        if list(r["frames"]) != sorted(r["frames"]):
            raise ValueError(f"{r['sample_id']}: frames must be increasing")
    return rows


def split_report(rows: list[dict]) -> dict:
    """Leakage checks on P2's split (validation only; P1 never re-splits): source videos used by
    more than one split, and same-video windows of different splits that overlap in frames."""
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    shared, overlaps = [], []
    for video, rs in by_video.items():
        if len({r["split"] for r in rs}) > 1:
            shared.append(video)
            for i, a in enumerate(rs):
                for b in rs[i + 1 :]:
                    if a["split"] != b["split"] and a["frames"] and b["frames"]:
                        if a["frames"][0] <= b["frames"][-1] and b["frames"][0] <= a["frames"][-1]:
                            overlaps.append((a["sample_id"], b["sample_id"]))
    return {
        "videos_in_multiple_splits": sorted(shared),
        "overlapping_windows_across_splits": overlaps,
    }


def _boxes(rows: list) -> np.ndarray:
    return np.array([b if b is not None else [np.nan] * 4 for b in rows], dtype=np.float32)


def _candidates(rows: list[list]) -> np.ndarray:
    k = max([len(c) for c in rows] + [1])
    out = np.full((len(rows), k, 4), np.nan, np.float32)
    for i, c in enumerate(rows):
        if c:
            out[i, : len(c)] = np.asarray(c, dtype=np.float32)
    return out


def extract(
    manifest: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    pose_fn: PoseFn | None = None,
    expected_fps: float | None = None,
) -> int:
    """Write <out_dir>/<sample_id>.npz for every sample not done yet; returns how many were written.

    Each .npz: times (T,) in seconds, kpts (T, 17, 3), person_boxes (T, 4),
    object_candidates (T, K, 4),
    frames, label, split, video, object_source, pose_model.
    """
    import cv2

    rows = read_manifest(manifest)
    report = split_report(rows)
    if report["videos_in_multiple_splits"]:
        warnings.warn(f"split shares source videos across splits: {report}", stacklevel=2)
    perception = perception_cfg()
    expected_fps = expected_fps or perception["sample_fps"]
    pose_model = perception["privacy"]["pose_model"].rsplit("/", 1)[-1]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out_dir / f"{r['sample_id']}.npz").exists()]
    pose_fn = pose_fn or rtmpose_fn()
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in todo:
        by_video[r["video"]].append(r)

    written = 0
    for video, vrows in by_video.items():
        cap = cv2.VideoCapture(str(Path(data_root) / video))
        if not cap.isOpened():
            raise FileNotFoundError(Path(data_root) / video)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        wanted = {f for r in vrows for f in r["frames"]}
        frames: dict[int, np.ndarray] = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(wanted))
        for f in range(min(wanted), max(wanted) + 1):  # sequential reads: per-frame seeks are slow
            ok, img = cap.read()
            if not ok:
                break
            if f in wanted:
                frames[f] = img
        cap.release()

        for r in vrows:
            times = np.asarray(r["frames"], dtype=float) / src_fps
            if len(times) > 1:
                rate = 1.0 / float(np.median(np.diff(times)))
                if abs(rate - expected_fps) > 0.2 * expected_fps:
                    warnings.warn(
                        f"{r['sample_id']}: frames are at {rate:.1f} fps, expected {expected_fps}",
                        stacklevel=2,
                    )
            pb = _boxes(r["person_boxes"])
            kpts = np.full((len(times), 17, 3), np.nan, np.float32)
            for i, f in enumerate(r["frames"]):
                if f in frames and np.isfinite(pb[i]).all():
                    kpts[i] = pose_fn(frames[f], pb[i].tolist())
            np.savez_compressed(
                out_dir / f"{r['sample_id']}.npz",
                times=times,
                kpts=kpts,
                person_boxes=pb,
                object_candidates=_candidates(r["object_candidates"]),
                frames=np.asarray(r["frames"]),
                label=r["label"],
                split=r["split"],
                video=video,
                object_source=r["object_source"],
                pose_model=pose_model,
            )
            written += 1
        frames.clear()
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--device", default="cpu", help="cpu or cuda (onnxruntime-gpu)")
    p.add_argument("--check-split-only", action="store_true", help="print the leakage report")
    a = p.parse_args(argv)
    if a.check_split_only:
        print(json.dumps(split_report(read_manifest(a.manifest)), indent=2))
        return
    if a.data_root is None or a.out_dir is None:
        p.error("--data-root and --out-dir are required for extraction")
    n = extract(a.manifest, a.data_root, a.out_dir, rtmpose_fn(device=a.device))
    print(f"wrote {n} pose files -> {a.out_dir}")


if __name__ == "__main__":
    main()
