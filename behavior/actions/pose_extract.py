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
     "object_source": "detector" | "gt_all_objects" | "none",
     "activity_span": [start_frame, end_frame]}     # optional: the annotated activity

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

Frames are decoded one at a time and only the ones that need a pose are kept, so memory does not
grow with the number of windows per video. Gaps longer than `seek_gap` frames are skipped with a
seek (as P2's clip_loader does); `seek_gap=None` decodes every frame in between.
With `fetch=True`, a video missing under --data-root is downloaded from MEVA's public S3 bucket
(no login) into a temporary folder and deleted after its windows are done.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import urllib.request
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
OBJECT_SOURCES = {"detector", "gt_all_objects", "none"}
SEEK_GAP = 150  # frames: longer gaps between needed frames are seeked over instead of decoded
MEVA_URL = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"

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


def meva_urls(video: str) -> list[str]:
    """Public URLs to try for meva/<clip>.r13.avi. The hour folder is usually the clip's END hour
    (Team 1's sam3_labels.clip_url), sometimes its start hour (P2's download_meva.s3_path)."""
    clip = Path(video).name.removesuffix(".r13.avi")
    date, start, end = clip.split(".")[:3]
    hours = dict.fromkeys([end[:2], start[:2]])
    return [f"{MEVA_URL}/{date}/{h}/{clip}.r13.avi" for h in hours]


def fetch_video(video: str, dest_dir: Path) -> Path:
    for url in meva_urls(video):
        dest = dest_dir / Path(video).name
        try:
            urllib.request.urlretrieve(url, dest)
            return dest
        except OSError:
            dest.unlink(missing_ok=True)
    raise FileNotFoundError(f"{video}: not under --data-root and not at {meva_urls(video)}")


def read_frames(cap, wanted: list[int], seek_gap: int | None = SEEK_GAP) -> Iterator[tuple]:
    """Yield (frame index, BGR image) for the sorted `wanted` frames, one frame in memory at a time.
    Decodes forward with grab(); seeks only across gaps longer than `seek_gap` (None: never)."""
    import cv2

    pos = None
    for f in wanted:
        if pos is None or (seek_gap is not None and f - pos > seek_gap):
            if pos is None and f <= (seek_gap or f):
                pos = 0  # near the start: decode from frame 0, no seek
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                pos = f
        while pos < f:
            if not cap.grab():
                return
            pos += 1
        ok, img = cap.read()
        if not ok:
            return
        pos += 1
        yield f, img


def extract(
    manifest: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    pose_fn: PoseFn | None = None,
    expected_fps: float | None = None,
    fetch: bool = False,
    seek_gap: int | None = SEEK_GAP,
    limit_videos: int | None = None,
) -> int:
    """Write <out_dir>/<sample_id>.npz for every sample not done yet; returns how many were written.

    Each .npz: times (T,) in seconds, kpts (T, 17, 3) NaN where no box or no frame,
    person_boxes (T, 4), object_candidates (T, K, 4), frames, label, split, video, object_source,
    pose_model, and activity_t (2,) seconds when the manifest gives `activity_span` (else NaN).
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
    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in todo:
        by_video[r["video"]].append(r)
    videos = list(by_video)[:limit_videos]
    if videos:
        pose_fn = pose_fn or rtmpose_fn()

    written, t0 = 0, time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for n, video in enumerate(videos, 1):
            vrows = by_video[video]
            path = Path(data_root) / video
            fetched = not path.exists() and fetch
            if fetched:
                path = fetch_video(video, Path(tmp))
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise FileNotFoundError(path)
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            boxes = [_boxes(r["person_boxes"]) for r in vrows]
            kpts = [np.full((len(r["frames"]), 17, 3), np.nan, np.float32) for r in vrows]
            need: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for ri, r in enumerate(vrows):
                for i, f in enumerate(r["frames"]):
                    if np.isfinite(boxes[ri][i]).all():
                        need[f].append((ri, i))
            for f, img in read_frames(cap, sorted(need), seek_gap):
                for ri, i in need[f]:
                    kpts[ri][i] = pose_fn(img, boxes[ri][i].tolist())
            cap.release()
            if fetched:
                path.unlink(missing_ok=True)

            for ri, r in enumerate(vrows):
                times = np.asarray(r["frames"], dtype=float) / src_fps
                if len(times) > 1:
                    rate = 1.0 / float(np.median(np.diff(times)))
                    if abs(rate - expected_fps) > 0.2 * expected_fps:
                        warnings.warn(
                            f"{r['sample_id']}: frames are at {rate:.1f} fps, "
                            f"expected {expected_fps}",
                            stacklevel=2,
                        )
                span = r.get("activity_span")
                np.savez_compressed(
                    out_dir / f"{r['sample_id']}.npz",
                    times=times,
                    kpts=kpts[ri],
                    person_boxes=boxes[ri],
                    object_candidates=_candidates(r["object_candidates"]),
                    frames=np.asarray(r["frames"]),
                    label=r["label"],
                    split=r["split"],
                    video=video,
                    object_source=r["object_source"],
                    pose_model=pose_model,
                    activity_t=np.asarray(span, float) / src_fps if span else np.full(2, np.nan),
                )
                written += 1
            if n % 10 == 0 or n == len(videos):
                el = time.time() - t0
                print(
                    f"{n}/{len(videos)} videos, {written} windows, {el / 60:.1f} min, "
                    f"~{el / n * (len(videos) - n) / 60:.0f} min left",
                    flush=True,
                )
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--device", default="cpu", help="cpu or cuda (onnxruntime-gpu)")
    p.add_argument("--check-split-only", action="store_true", help="print the leakage report")
    p.add_argument("--fetch", action="store_true", help="download missing videos from MEVA's S3")
    p.add_argument("--limit-videos", type=int, help="only the first N videos (pilot)")
    a = p.parse_args(argv)
    if a.check_split_only:
        print(json.dumps(split_report(read_manifest(a.manifest)), indent=2))
        return
    if a.data_root is None or a.out_dir is None:
        p.error("--data-root and --out-dir are required for extraction")
    n = extract(
        a.manifest,
        a.data_root,
        a.out_dir,
        rtmpose_fn(device=a.device),
        fetch=a.fetch,
        limit_videos=a.limit_videos,
    )
    print(f"wrote {n} pose files -> {a.out_dir}")


if __name__ == "__main__":
    main()
