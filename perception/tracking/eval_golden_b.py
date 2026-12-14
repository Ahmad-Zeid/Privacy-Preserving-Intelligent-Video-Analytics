"""Score tracker versions on golden set B (P4): HOTA / IDF1 / MOTA for people and bags.

python -m perception.tracking.eval_golden_b --gt-root DRIVE/labels/golden_B/ground_truth \
    --videos-dir ~/meva --out-dir runs/tracking-golden-b [--finetuned-weights model.pth]

For each window of data/splits/golden_tracking_windows.csv: read the clip (downloaded from MEVA
into --videos-dir if missing), run the pipeline's detector, pose and head blur ONCE at its own
fps (configs/perception.yaml `sample_fps`), then every version of
configs/tracking/golden_b_variants.yaml on the same detections. Only the 50 labeled frames (5 fps)
are scored, in the labeled 1280-px frames' pixels. Writes the tracker files and metrics.json
(git commit, configs, scores, stitching joins).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import urllib.request
from itertools import groupby
from pathlib import Path

import numpy as np
import yaml

from evaluation.team1.tracking_metrics import drop_ignored, mot_rows, read_gt, score, write_rows

REPO = Path(__file__).resolve().parents[2]
SETS = {"GoldenB_person": "person", "GoldenB_bag": "bag"}  # golden B set -> tracking group
GT_WIDTH = 1280  # golden B frames are saved 1280 px wide


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        nested = isinstance(v, dict) and v and isinstance(out.get(k), dict)
        out[k] = deep_merge(out[k], v) if nested else v
    return out


def available_variants(versions: dict, finetuned_weights: str | None) -> dict:
    """Skip only variants requiring a missing checkpoint, before running the detector."""
    if finetuned_weights:
        return versions
    ready = {k: v for k, v in versions.items() if v.get("reid_weights") != "finetuned"}
    if not ready:
        raise ValueError("All selected tracker variants require --finetuned-weights")
    if len(ready) < len(versions):
        print("Skipping fine-tuned variants (no --finetuned-weights supplied)")
    return ready


def labeled_frames(first: int, fps: float, window: dict) -> dict[int, int]:
    """Source frame -> labeled frame number (1..n), as golden_tracking.window_frames."""
    step = round(fps / float(window["sample_fps"]))
    n = round((float(window["end_s"]) - float(window["start_s"])) * float(window["sample_fps"]))
    return {first + k * step: k + 1 for k in range(n)}


def perceive(video: Path, window: dict, cfg: dict, detector, blurrer):
    """[(source frame, head-blurred BGR frame, sv.Detections)] at sample_fps, and frame info."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / cfg["sample_fps"]))
    first = round(float(window["start_s"]) * fps)
    last = round(float(window["end_s"]) * fps)
    for _ in range(first):  # read in order: seeking is not exact in every video format
        cap.grab()
    frames = []
    for f in range(first, last):
        ok, frame = cap.read()
        if not ok:
            break
        if (f - first) % step:
            continue
        det = detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        det.xyxy = np.clip(det.xyxy, 0, [w, h, w, h])
        person = det.data["cls"] == "person"
        kpts, heads = np.full((len(det), 17, 3), np.nan), np.full((len(det), 4), np.nan)
        kpts[person], heads[person] = blurrer(frame, det.xyxy[person])  # blurs `frame` in place
        det.data["kpts"], det.data["head"] = kpts, heads
        frames.append((f, frame, det))
    cap.release()
    return frames, labeled_frames(first, fps, window), fps / step, w


def interrupt(frames, gap_frames: int):
    """Simulate two outages at the thirds of a window without changing any labeled frame.

    Only the tracker clock advances. No inserted frame can contribute a box or a score.
    This isolates repeated ID recovery on real crops, not changes in pose during an actual exit.
    """
    if gap_frames < 0:
        raise ValueError("gap_frames must be non-negative")
    if not gap_frames:
        return frames
    if len(frames) < 3:
        raise ValueError("need at least three frames for two gaps")
    out = []
    for i, (f, image, det) in enumerate(frames):
        if i in (len(frames) // 3, 2 * len(frames) // 3):
            out.extend([(None, None, det[:0])] * gap_frames)
        out.append((f, image, det))
    return out


def track(frames, fps: float, tcfg: dict, embedder):
    """Run one tracker version: [(source frame, id, class, box, conf)] and the stitching joins."""
    from perception.tracking.grouped_bytetrack import GroupedTracker
    from perception.tracking.reid_relink import ReidRelinker
    from perception.tracking.short_tracks import (
        duplicate_person_ids,
        same_body_merges,
        short_track_ids,
    )
    from perception.tracking.stitch import TrackletStitcher

    tracker = GroupedTracker(tcfg, fps)
    reid, stitch = tcfg["reid"], tcfg["stitch"]
    relinker = stitcher = None
    if reid.get("enabled"):
        relinker = ReidRelinker(reid, fps, tcfg["lost_track_seconds"], embedder=embedder)
    if stitch.get("enabled"):
        stitcher = TrackletStitcher(
            stitch, reid["classes"], reid["min_box_height_px"], fps, embedder
        )
    out, nums = [], []
    for n, (f, frame, det) in enumerate(frames, 1):
        d = tracker(copy.deepcopy(det))
        if relinker is not None:
            d = relinker(d, frame)
        if stitcher is not None:
            stitcher.observe(d, frame)
        if d is not None:
            ids, cls = d.tracker_id.tolist(), d.data["cls"]
            poses = d.data.get("kpts", [None] * len(ids))
            rows = zip(ids, cls, d.xyxy, d.confidence, poses, strict=True)
            rows = [(f, t, c, b, s, k) for t, c, b, s, k in rows]
            out += rows
            nums += [n] * len(rows)
    if tracker.bags:
        bags = tracker.bags
        remap = bags.solve()
        for n, recovered in bags.recovered.items():
            for tid, box in recovered:
                out.append((frames[n - 1][0], tid, box.cls, np.asarray(box.xyxy), box.score, None))
                nums.append(n)
        pairs = sorted(zip(nums, out, strict=True), key=lambda pair: pair[0])
        nums = [n for n, _ in pairs]
        out = [(f, remap.get(t, t), *rest) for _, (f, t, *rest) in pairs]
    if stitcher is not None:
        stitcher.solve()
        pairs = zip(nums, out, strict=True)
        out = [(f, stitcher.relabel(t, n), *rest) for n, (f, t, *rest) in pairs]
        best = {}  # a stitched hand-over can give two boxes of a frame one id: keep the surer one
        for row in out:
            if row[:2] not in best or row[4] > best[row[:2]][4]:
                best[row[:2]] = row
        out = [row for row in out if best[row[:2]] is row]

    def poses_by_frame():
        for _, rows in groupby(out, key=lambda row: row[0]):
            yield [
                dict(
                    track_id=t,
                    cls=c,
                    bbox=b.round(1),
                    score=round(float(s), 3),
                    kpts=k.round(2) if k is not None else None,
                )
                for _, t, c, b, s, k in rows
            ]

    drop = short_track_ids(((t, c) for _, t, c, *_ in out), tcfg.get("min_track_seconds"),
                           tcfg["groups"], fps)  # fmt: skip
    drop |= duplicate_person_ids(poses_by_frame(), tcfg.get("duplicate_pose"))
    merges = same_body_merges(poses_by_frame(), tcfg.get("same_body"), fps)
    merges = {new: old for new, old in merges.items() if not {new, old} & drop}
    if merges:  # one body under two ids: keep the older id, and the surer box where both are seen
        out = [(f, merges.get(t, t), *rest) for f, t, *rest in out]
        best = {}
        for row in out:
            if row[:2] not in best or row[4] > best[row[:2]][4]:
                best[row[:2]] = row
        out = [row for row in out if best[row[:2]] is row]
    out = [row[:5] for row in out if row[1] not in drop]
    links = stitcher.links if stitcher else []
    if tracker.bags:
        links = links + [dict(link, by="stationary_bag") for link in tracker.bags.links]
    return out, links


def run(gt_root: Path, videos_dir: Path, out_dir: Path, config: Path, variants: Path,
        finetuned_weights: str | None, reentry_gap_s: float = 0.0) -> dict:  # fmt: skip
    from perception.detector.rfdetr_detector import Detector
    from perception.labeling.sam3_labels import clip_url
    from perception.privacy.head_blur import HeadBlurrer
    from perception.reid.dinov2 import embedder_from_config
    from serving.pipeline.run import git_commit

    cfg = yaml.safe_load(config.read_text())
    if reentry_gap_s < 0:
        raise ValueError("reentry gap cannot be negative")
    if reentry_gap_s:
        out_dir = out_dir / f"simulated-gaps-{reentry_gap_s:g}s"
    versions = available_variants(
        yaml.safe_load(variants.read_text())["variants"], finetuned_weights
    )
    windows = list(csv.DictReader(open(REPO / "data/splits/golden_tracking_windows.csv")))
    reid = cfg["tracking"]["reid"]
    embedders = {"frozen": embedder_from_config(reid | {"weights": None})}
    if finetuned_weights:
        embedders["finetuned"] = embedder_from_config(reid | {"weights": finetuned_weights})
    detector, blurrer = Detector(cfg["detector"]), HeadBlurrer(cfg["privacy"])
    groups = cfg["tracking"]["groups"]
    joins: dict[str, dict] = {v: {} for v in versions}

    videos_dir.mkdir(parents=True, exist_ok=True)
    for n, window in enumerate(windows, 1):
        seq = f"{n}_{window['clip']}"
        video = videos_dir / f"{window['clip']}.r13.avi"
        if not video.exists():
            print(f"downloading {window['clip']}", flush=True)
            urllib.request.urlretrieve(clip_url(window["clip"]), video)
        frames, frame_map, fps, width = perceive(video, window, cfg, detector, blurrer)
        print(f"{seq}: {len(frames)} frames", flush=True)
        frames = interrupt(frames, round(reentry_gap_s * fps))
        for name, v in versions.items():
            tcfg = deep_merge(cfg["tracking"], v.get("tracking", {}))
            # Preserve earlier ablations unless the variant explicitly enables bag recovery.
            if not v.get("bag_continuity"):
                tcfg.pop("bag_continuity", None)
            emb = embedders[v.get("reid_weights", "frozen")]
            boxes, joins[name][seq] = track(frames, fps, tcfg, emb)
            for set_name, group in SETS.items():
                kept = [(f, t, b, s) for f, t, c, b, s in boxes if c in groups[group]]
                rows = mot_rows(kept, frame_map, GT_WIDTH / width)
                gt = read_gt(gt_root / f"{set_name}-test" / seq / "gt" / "gt.txt")
                write_rows(out_dir / set_name / name / f"{seq}.txt", drop_ignored(rows, gt))

    scores = {
        s: {name: score(gt_root / f"{s}-test", out_dir / s / name) for name in versions}
        for s in SETS
    }
    result = {
        "git_commit": git_commit(), "config": cfg, "variants": versions,
        "simulated_gap_seconds": reentry_gap_s,
        "finetuned_weights": finetuned_weights, "scores": scores, "stitch_joins": joins,
    }  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    for s in SETS:
        for name in versions:
            c = scores[s][name]["combined"]
            print(
                f"{s:15} {name:26} HOTA {c['HOTA']:5.1f} IDF1 {c['IDF1']:5.1f} "
                f"MOTA {c['MOTA']:6.1f} recall {c['recall']:5.1f} "
                f"precision {c['precision']:5.1f} IDSW {c['IDSW']} FP {c['FP']}"
            )
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--gt-root", type=Path, required=True, help="golden_B/ground_truth")
    p.add_argument("--videos-dir", type=Path, required=True, help="MEVA clips (fetched if missing)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=REPO / "configs/perception.yaml")
    variants = REPO / "configs/tracking/golden_b_variants.yaml"
    p.add_argument("--variants", type=Path, default=variants)
    p.add_argument("--finetuned-weights", help="model.pth of a train_dinov2.py run")
    p.add_argument(
        "--reentry-gap-s",
        type=float,
        default=0.0,
        help="Stress test only. Insert two simulated detection outages of this duration.",
    )
    a = p.parse_args(argv)
    run(
        a.gt_root,
        a.videos_dir,
        a.out_dir,
        a.config,
        a.variants,
        a.finetuned_weights,
        a.reentry_gap_s,
    )


if __name__ == "__main__":
    main()
