"""Turn one frame's tracked arrays into a contract-valid `TracksFrame` record."""

from __future__ import annotations

import numpy as np

from contracts.schemas import Track, TracksFrame


def frame_record(
    video_id: str,
    frame: int,
    t: float,
    track_ids: np.ndarray,
    classes: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    kpts: np.ndarray,
    heads: np.ndarray,
) -> TracksFrame:
    """kpts: (N, 17, 3) and heads: (N, 4), NaN rows for non-persons / missing head boxes."""
    tracks = []
    for i, tid in enumerate(track_ids):
        person = classes[i] == "person"
        has_kpts = person and not np.isnan(kpts[i]).any()
        has_head = person and not np.isnan(heads[i]).any()
        tracks.append(
            Track(
                track_id=int(tid),
                cls=str(classes[i]),
                bbox=tuple(round(float(v), 1) for v in boxes[i]),
                score=round(float(np.clip(scores[i], 0.0, 1.0)), 3),
                kpts=[tuple(round(float(v), 2) for v in k) for k in kpts[i]] if has_kpts else None,
                head_bbox=tuple(round(float(v), 1) for v in heads[i]) if has_head else None,
            )
        )
    return TracksFrame(video_id=video_id, frame=frame, t=round(t, 3), tracks=tracks)
