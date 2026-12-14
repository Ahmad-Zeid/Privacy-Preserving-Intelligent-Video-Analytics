"""ByteTrack, one tracker per class group (person / bag), with video-wide unique IDs."""

from __future__ import annotations

from typing import Any

import numpy as np

from perception.tracking.bags import BagContinuity, Box


class GroupedTracker:
    def __init__(self, cfg: dict[str, Any], fps: float):
        from trackers import ByteTrackTracker

        self.groups = {g: set(classes) for g, classes in cfg["groups"].items()}
        overrides = cfg.get("group_overrides") or {}  # e.g. lower thresholds for small bags
        if unknown := set(overrides) - set(self.groups):
            raise ValueError(f"group_overrides for unknown groups: {sorted(unknown)}")
        self.trackers = {}
        self.bags = None
        self.duplicate_iou = {}  # per group; None: keep every box
        for g in self.groups:
            c = cfg | overrides.get(g, {})
            if g == "bag" and (bag_cfg := cfg.get("bag_continuity")):
                self.bags = BagContinuity(bag_cfg, fps, c["minimum_consecutive_frames"])
            self.duplicate_iou[g] = c.get("duplicate_iou")
            self.trackers[g] = ByteTrackTracker(
                frame_rate=fps,
                # ByteTrack takes a buffer in 30 fps units and scales it to frame_rate itself.
                # Passing sampled frames here shrinks a 3 s budget to 1 s at 10 fps.
                lost_track_buffer=round(c["lost_track_seconds"] * 30),
                track_activation_threshold=c["track_activation_threshold"],
                high_conf_det_threshold=c["high_conf_det_threshold"],
                minimum_consecutive_frames=c["minimum_consecutive_frames"],
            )
        self._ids: dict[tuple[str, int], int] = {}  # (group, tracker's own id) -> video-wide id

    def __call__(self, det):
        """Update all trackers with one frame's detections (needs data['cls']).

        Returns only confirmed tracks, with tracker_id unique across groups. Per-detection
        `data` (class name, keypoints, head box) is carried through.
        """
        import supervision as sv

        parts = []
        for g, classes in self.groups.items():
            d = det[np.isin(det.data["cls"], list(classes))]
            if (iou := self.duplicate_iou[g]) is not None:
                d = d[keep_non_duplicates(d.xyxy, d.confidence, iou)]
            d = self.trackers[g].update(d)
            if g == "bag" and self.bags is not None:
                pending = _boxes(d[d.tracker_id < 0])
            d = d[d.tracker_id >= 0]  # -1 = not confirmed yet
            if len(d):
                d.tracker_id = np.array(
                    [self._ids.setdefault((g, int(t)), len(self._ids)) for t in d.tracker_id]
                )
                parts.append(d)
            if g == "bag" and self.bags is not None:
                self.bags.observe(pending + _boxes(d))
        return sv.Detections.merge(parts) if parts else None


def _boxes(d) -> list[tuple[int, Box]]:
    if not len(d):
        return []
    return [
        (int(tid), Box(str(d.data["cls"][i]), tuple(d.xyxy[i]), float(d.confidence[i])))
        for i, tid in enumerate(d.tracker_id)
    ]


def keep_non_duplicates(
    xyxy: np.ndarray, conf: np.ndarray | None, iou_threshold: float
) -> np.ndarray:
    """Indices of the boxes to keep when the detector draws one object twice.

    Two boxes in one group that overlap with IoU >= `iou_threshold` are the same object (the
    detector has no class-agnostic NMS, so e.g. a bag can come out twice): keep the more confident
    one. The threshold is high on purpose: people standing close overlap for real (IoU up to ~0.8
    in MEVA crowds) and must both stay.
    """
    n = len(xyxy)
    if n < 2:
        return np.arange(n)
    order = np.argsort(-(conf if conf is not None else np.ones(n)), kind="stable")
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    keep: list[int] = []
    for i in order:
        if keep:
            k = np.array(keep)
            lo = np.maximum(xyxy[k, :2], xyxy[i, :2])  # top-left of the intersection
            hi = np.minimum(xyxy[k, 2:], xyxy[i, 2:])  # bottom-right
            inter = np.clip(hi - lo, 0, None).prod(axis=1)
            iou = inter / np.maximum(area[k] + area[i] - inter, 1e-9)
            if (iou >= iou_threshold).any():
                continue
        keep.append(int(i))
    return np.array(sorted(keep), dtype=int)
