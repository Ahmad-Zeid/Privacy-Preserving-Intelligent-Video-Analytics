"""Ownership scores: owner accuracy, state accuracy and time until the correct owner is found.

Both inputs are ownership.jsonl records (`OwnershipFrame`). The true file may be sampled more
sparsely than the predictions (e.g. golden windows at 5 fps, pipeline at 10 fps): every true frame
is paired with the predicted frame of the same video nearest in time, within `max_offset_s`. A true
frame with no predicted frame in reach counts as wrong for every object in it, so a model can't gain
by skipping frames.

Owner IDs are compared directly, so both files must use the same track IDs, e.g. predictions made
on the hand-corrected tracks. Scoring on Team 1's tracks needs their IDs mapped to the labeled ones
first.

- **Owner accuracy:** over (frame, object) pairs whose true owner is known (not None), the share
  where the predicted owner is the true owner.
- **State accuracy:** over every true (frame, object), the share with the right `state`.
- **..._detected:** the same, over the pairs where the object is in the predictions, i.e. the
  detector found it. With a detector that misses most bags (synthetic_realistic.yaml), the two
  above are capped by its recall; these measure the ownership model alone. `detected_share` is the
  share of true (frame, object) pairs that were predicted.
- **Time to correct owner:** each object's true history is cut into stretches with one owner (a
  handoff starts a new stretch). For each stretch: seconds from its first frame until the prediction
  becomes the true owner *and stays correct to the end of the stretch*. A guess that is right at
  first and then flips does not count as found. Never stably correct = not found. A frame where the
  object is missing from the predictions (e.g. the detector missed it) neither breaks nor starts
  this; owner and state accuracy still count it as wrong.
"""

from __future__ import annotations

import bisect
import statistics
from collections import defaultdict

from contracts.schemas import ObjectOwnership, OwnershipFrame


def _pair_frames(
    pred: list[OwnershipFrame], true: list[OwnershipFrame], max_offset_s: float
) -> list[tuple[OwnershipFrame, OwnershipFrame | None]]:
    by_video: dict[str, list[OwnershipFrame]] = defaultdict(list)
    for fr in pred:
        by_video[fr.video_id].append(fr)
    times = {}
    for v, frs in by_video.items():
        frs.sort(key=lambda f: f.t)
        times[v] = [f.t for f in frs]

    pairs = []
    for tf in true:
        frs, ts = by_video.get(tf.video_id, []), times.get(tf.video_id, [])
        i = bisect.bisect_left(ts, tf.t)
        near = [j for j in (i - 1, i) if 0 <= j < len(ts)]
        best = min(near, key=lambda j: abs(ts[j] - tf.t), default=None)
        ok = best is not None and abs(ts[best] - tf.t) <= max_offset_s
        pairs.append((tf, frs[best] if ok else None))
    return pairs


def owner_metrics(
    pred: list[OwnershipFrame], true: list[OwnershipFrame], max_offset_s: float
) -> dict:
    owner_ok = owner_n = state_ok = state_n = 0
    det_owner_ok = det_owner_n = det_state_ok = det_n = 0
    # (video, object) -> [(t, true owner, predicted owner is correct, object was predicted)]
    history: dict[tuple[str, int], list[tuple[float, int | None, bool, bool]]] = defaultdict(list)

    for tf, pf in _pair_frames(pred, true, max_offset_s):
        predicted: dict[int, ObjectOwnership] = (
            {o.object_track_id: o for o in pf.objects} if pf is not None else {}
        )
        for o in tf.objects:
            p = predicted.get(o.object_track_id)
            state_n += 1
            state_ok += p is not None and p.state == o.state
            correct = p is not None and p.owner_track_id == o.owner_track_id
            if o.owner_track_id is not None:
                owner_n += 1
                owner_ok += correct
            if p is not None:
                det_n += 1
                det_state_ok += p.state == o.state
                if o.owner_track_id is not None:
                    det_owner_n += 1
                    det_owner_ok += correct
            history[(tf.video_id, o.object_track_id)].append(
                (tf.t, o.owner_track_id, correct, p is not None)
            )

    stretches = []
    for (video, obj), rows in sorted(history.items()):
        rows.sort(key=lambda r: r[0])
        start = 0
        for k in range(1, len(rows) + 1):
            if k == len(rows) or rows[k][1] != rows[start][1]:
                if rows[start][1] is not None:
                    stretches.append(_time_to_correct(video, obj, rows[start:k]))
                start = k

    found = [s["time_to_correct_s"] for s in stretches if s["time_to_correct_s"] is not None]
    return {
        "owner_accuracy": round(owner_ok / owner_n, 4) if owner_n else None,
        "n_owner_samples": owner_n,
        "state_accuracy": round(state_ok / state_n, 4) if state_n else None,
        "n_state_samples": state_n,
        "owner_accuracy_detected": round(det_owner_ok / det_owner_n, 4) if det_owner_n else None,
        "state_accuracy_detected": round(det_state_ok / det_n, 4) if det_n else None,
        "detected_share": round(det_n / state_n, 4) if state_n else None,
        "time_to_correct_owner": {
            "n_stretches": len(stretches),
            "found_rate": round(len(found) / len(stretches), 4) if stretches else None,
            "mean_s": round(statistics.mean(found), 3) if found else None,
            "median_s": round(statistics.median(found), 3) if found else None,
        },
        "stretches": stretches,
    }


def _time_to_correct(
    video: str, obj: int, rows: list[tuple[float, int | None, bool, bool]]
) -> dict:
    """rows: one owner's stretch, sorted by time. The first predicted row from which every
    predicted row is correct (rows where the object was not predicted are skipped)."""
    k = len(rows)
    while k > 0 and (rows[k - 1][2] or not rows[k - 1][3]):
        k -= 1
    while k < len(rows) and not rows[k][3]:
        k += 1
    return {
        "video_id": video,
        "object_track_id": obj,
        "true_owner": rows[0][1],
        "t_start": rows[0][0],
        "t_end": rows[-1][0],
        "time_to_correct_s": round(rows[k][0] - rows[0][0], 3) if k < len(rows) else None,
    }
