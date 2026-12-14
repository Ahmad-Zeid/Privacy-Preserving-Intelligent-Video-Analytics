"""Video -> tracks.jsonl (Team 1 baseline pipeline).

Order (must not change): decode at sample_fps -> detect -> pose -> BLUR HEADS -> track -> write.
With `tracking.stitch.enabled`, the track pieces of one person are joined after the last frame and
tracks.jsonl is rewritten with the joined ids (same format). With `tracking.bag_continuity`,
the same pass restores confirmed bags' first sightings and joins stationary pieces. Then ids
seen for less than `tracking.min_track_seconds` in the whole clip (ghost boxes) are removed.

python -m perception.run VIDEO --out tracks.jsonl [--blurred-video b.mp4] [--start 180 --end 200]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from contracts.schemas import TracksFrame
from perception.detector.rfdetr_detector import Detector
from perception.privacy.head_blur import HeadBlurrer
from perception.tracking.grouped_bytetrack import GroupedTracker
from perception.tracking.reid_relink import ReidRelinker
from perception.tracking.short_tracks import (
    duplicate_person_ids,
    same_body_merges,
    short_track_ids,
)
from perception.tracking.stitch import TrackletStitcher
from perception.tracks_writer import frame_record

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "perception.yaml"


def run(
    video: Path,
    out: Path,
    cfg: dict,
    video_id: str | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    blurred_video: Path | None = None,
) -> int:
    video_id = video_id or video.name.split(".r13")[0].removesuffix(video.suffix)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / cfg["sample_fps"]))
    first = round(start_s * src_fps)
    last = round(end_s * src_fps) if end_s is not None else None

    detector = Detector(cfg["detector"])
    blurrer = HeadBlurrer(cfg["privacy"])
    tracker = GroupedTracker(cfg["tracking"], fps=src_fps / step)
    reid_cfg = cfg["tracking"].get("reid", {})
    stitch_cfg = cfg["tracking"].get("stitch", {})
    relinker = stitcher = embedder = None
    if reid_cfg.get("enabled") or stitch_cfg.get("enabled"):
        from perception.reid.dinov2 import embedder_from_config

        embedder = embedder_from_config(reid_cfg)  # one re-ID model, shared by both steps
    if reid_cfg.get("enabled"):
        lost_s = cfg["tracking"]["lost_track_seconds"]  # re-link only after ByteTrack gives up
        relinker = ReidRelinker(reid_cfg, fps=src_fps / step, min_lost_seconds=lost_s,
                                embedder=embedder)  # fmt: skip
    if stitch_cfg.get("enabled"):
        stitcher = TrackletStitcher(stitch_cfg, reid_cfg["classes"], reid_cfg["min_box_height_px"],
                                    fps=src_fps / step, embedder=embedder)  # fmt: skip
    writer = None
    out.parent.mkdir(parents=True, exist_ok=True)
    if blurred_video:
        # Head-blurred frames, no drawings: the only video that leaves perception (renderers
        # draw on this, never on the raw video).
        blurred_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(blurred_video), fourcc, src_fps / step, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write video to {blurred_video}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    n, t0 = 0, time.perf_counter()
    with open(out, "w", encoding="utf-8") as f:
        for frame_idx in range(first, last if last is not None else 10**9):
            ok, frame = cap.read()
            if not ok:
                break
            if (frame_idx - first) % step:
                continue
            det = detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            det.xyxy = np.clip(det.xyxy, 0, [w, h, w, h])
            is_person = det.data["cls"] == "person"
            kpts = np.full((len(det), 17, 3), np.nan)
            heads = np.full((len(det), 4), np.nan)
            # Blur heads of ALL person detections (even weak ones) before tracking sees the frame.
            kpts[is_person], heads[is_person] = blurrer(frame, det.xyxy[is_person])
            det.data["kpts"], det.data["head"] = kpts, heads

            tracked = tracker(det)
            if relinker is not None:
                tracked = relinker(tracked, frame)  # frame is already head-blurred
            if stitcher is not None:
                stitcher.observe(tracked, frame)  # frame is already head-blurred
            t = frame_idx / src_fps
            if tracked is None:
                rec = TracksFrame(video_id=video_id, frame=frame_idx, t=round(t, 3), tracks=[])
            else:
                d = tracked
                rec = frame_record(video_id, frame_idx, t, d.tracker_id, d.data["cls"], d.xyxy,
                                   d.confidence, d.data["kpts"], d.data["head"])  # fmt: skip
            f.write(rec.model_dump_json(exclude_none=True) + "\n")

            if writer is not None:
                writer.write(frame)  # already head-blurred
            n += 1
    if writer is not None:
        writer.release()
    dt = time.perf_counter() - t0
    print(f"{n} frames in {dt:.1f}s ({n / dt:.1f} fps) -> {out}")
    if relinker is not None:
        print(f"re-ID gave {len(relinker.links)} lost people their old id back")
    if stitcher is not None:
        stitcher.solve()
        if stitcher.cuts:
            print(f"stitching cut {len(stitcher.cuts)} ids where the look changed: {stitcher.cuts}")
        print(f"stitching joined {len(stitcher.links)} track pieces: {stitcher.links}")
    bags = tracker.bags
    remap = bags.solve() if bags else {}
    if bags:
        print(
            f"bags: recovered {sum(map(len, bags.recovered.values()))} detections, "
            f"joined {len(remap)} stationary pieces: {bags.links}"
        )
    rewrite_ids(
        out,
        remap,
        relabel=stitcher.relabel if stitcher else None,
        recovered=bags.recovered if bags else None,
    )
    drop = short_track_ids(sightings(out), cfg["tracking"].get("min_track_seconds"),
                           cfg["tracking"]["groups"], src_fps / step)  # fmt: skip
    with out.open(encoding="utf-8") as records:
        duplicates = duplicate_person_ids(
            (json.loads(line)["tracks"] for line in records), cfg["tracking"].get("duplicate_pose")
        )
    with out.open(encoding="utf-8") as records:
        merges = same_body_merges(
            (json.loads(line)["tracks"] for line in records),
            cfg["tracking"].get("same_body"),
            src_fps / step,
        )
    merges = {new: old for new, old in merges.items() if not {new, old} & (drop | duplicates)}
    if duplicates:
        print(f"dropped duplicate person tracks: {sorted(duplicates)}")
    if merges:
        print(f"merged person ids on one body (newer -> older): {merges}")
    if drop or duplicates or merges:
        rewrite_ids(out, merges, drop | duplicates)
    if drop:
        print(f"dropped {len(drop)} ghost tracks (shorter than min_track_seconds): {sorted(drop)}")
    return n


def sightings(path: Path):
    """(track id, class) for every track of every frame of a tracks.jsonl."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            for t in json.loads(line)["tracks"]:
                yield t["track_id"], t["cls"]


def rewrite_ids(path: Path, remap: dict[int, int], drop: set[int] = frozenset(),
                relabel=None, recovered=None) -> None:  # fmt: skip
    """Rewrite tracks.jsonl in place with `remap` ({old id: new id}) after `relabel(id, frame)`
    (frame = line number, from 1), including any recovered bag detections at their original
    frames. Remove tracks whose new id is in `drop`. Every line stays valid,
    frames left with no track keep `tracks: []`. If two boxes of a frame end up with one id (a
    stitched hand-over), the more confident one is kept."""
    if not remap and not drop and relabel is None and not recovered:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
        for n, line in enumerate(src, 1):
            rec = json.loads(line)
            if recovered:
                for tid, box in recovered.get(n, ()):
                    rec["tracks"].append(
                        dict(
                            track_id=tid,
                            cls=box.cls,
                            bbox=[round(float(v), 1) for v in box.xyxy],
                            score=round(float(np.clip(box.score, 0.0, 1.0)), 3),
                        )
                    )
            for t in rec["tracks"]:
                tid = relabel(t["track_id"], n) if relabel else t["track_id"]
                t["track_id"] = remap.get(tid, tid)
            best = {}
            for t in rec["tracks"]:
                if t["track_id"] not in drop:
                    old = best.get(t["track_id"])
                    if old is None or t.get("score", 0) > old.get("score", 0):
                        best[t["track_id"]] = t
            rec["tracks"] = [t for t in rec["tracks"] if best.get(t["track_id"]) is t]
            dst.write(TracksFrame.model_validate(rec).model_dump_json(exclude_none=True) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--video-id")
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--end", type=float, help="seconds")
    p.add_argument("--blurred-video", type=Path, help="also save the head-blurred frames here")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    run(a.video, a.out, cfg, a.video_id, a.start, a.end, a.blurred_video)


if __name__ == "__main__":
    main()
