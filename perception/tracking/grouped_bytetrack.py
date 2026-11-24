"""ByteTrack, one tracker per class group (person / bag), with video-wide unique IDs."""

from __future__ import annotations

from typing import Any

import numpy as np


class GroupedTracker:
    def __init__(self, cfg: dict[str, Any], fps: float):
        from trackers import ByteTrackTracker

        self.groups = {g: set(classes) for g, classes in cfg["groups"].items()}
        self.trackers = {
            g: ByteTrackTracker(
                frame_rate=fps,
                lost_track_buffer=round(cfg["lost_track_seconds"] * fps),
                track_activation_threshold=cfg["track_activation_threshold"],
                high_conf_det_threshold=cfg["high_conf_det_threshold"],
                minimum_consecutive_frames=cfg["minimum_consecutive_frames"],
            )
            for g in self.groups
        }
        self._ids: dict[tuple[str, int], int] = {}  # (group, tracker's own id) -> video-wide id

    def __call__(self, det):
        """Update all trackers with one frame's detections (needs data['cls']).

        Returns only confirmed tracks, with tracker_id unique across groups. Per-detection
        `data` (class name, keypoints, head box) is carried through.
        """
        import supervision as sv

        parts = []
        for g, classes in self.groups.items():
            d = self.trackers[g].update(det[np.isin(det.data["cls"], list(classes))])
            d = d[d.tracker_id >= 0]  # -1 = not confirmed yet
            if len(d):
                d.tracker_id = np.array(
                    [self._ids.setdefault((g, int(t)), len(self._ids)) for t in d.tracker_id]
                )
                parts.append(d)
        return sv.Detections.merge(parts) if parts else None
