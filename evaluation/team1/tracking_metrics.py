"""Tracking scores (P4): HOTA, IDF1, MOTA on golden set B, MOTChallenge format.

Golden set B (decision 0008, built by `perception/labeling/golden_tracking_truth.py`): 6 windows of
50 frames at 5 fps, boxes in 1280-px frames, two sets (`GoldenB_person`, `GoldenB_bag`, bags as one
class), ignore regions as flag 0 + class 8. The scoring is `trackers.eval` (Apache 2.0, in the
`tracking`/`perception` extra), written to match TrackEval.

Two details that change numbers:
- **Empty files.** `trackers.eval` refuses an empty MOT file. Here an empty ground truth means
  "nothing to find" and an empty tracker file means "found nothing" (every labeled box a miss), as
  in TrackEval. Golden B's bag set has two empty windows, and a weak tracker can find no bag at all.
- **Ignore regions.** TrackEval excuses only one tracker box per ignore box, so tracker boxes lying
  mostly inside an ignore box (intersection > `min_ioa` of their own area, Caltech protocol) are
  dropped first: the same rule as `golden_tracking_truth.drop_ignored`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

IGNORE_FLAG, IGNORE_CLASS = 0, 8  # golden B's ignore boxes: flag 0, class 8 ("distractor")


def mot_rows(
    boxes: Iterable[tuple[int, int, np.ndarray, float]], frame_map: dict[int, int], scale: float
) -> list[list[float]]:
    """Tracker boxes -> MOTChallenge rows `frame, id, x, y, w, h, conf, -1, -1, -1`.

    `boxes`: (source frame, track id, [x1, y1, x2, y2] in source pixels, confidence). Only frames in
    `frame_map` (source frame -> labeled frame number, from 1) are kept. Track ids are shifted by 1
    (MOTChallenge ids start at 1); `scale` maps source pixels to the labeled frames' pixels.
    """
    rows = []
    for frame, tid, (x1, y1, x2, y2), conf in boxes:
        if frame in frame_map:
            x, y, w, h = x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale
            rows.append([frame_map[frame], int(tid) + 1, x, y, w, h, float(conf), -1, -1, -1])
    return sorted(rows)


def drop_ignored(rows: Sequence, gt: Sequence, min_ioa: float = 0.5) -> list:
    """`rows` without the boxes mostly inside an ignore box of the same frame (see module doc)."""
    ignore: dict[int, list] = {}
    for r in gt:
        if int(r[6]) == IGNORE_FLAG and int(r[7]) == IGNORE_CLASS:
            ignore.setdefault(int(r[0]), []).append([float(v) for v in r[2:6]])

    def inside(r) -> bool:
        x, y, w, h = (float(v) for v in r[2:6])
        for gx, gy, gw, gh in ignore.get(int(r[0]), []):
            iw = min(x + w, gx + gw) - max(x, gx)
            ih = min(y + h, gy + gh) - max(y, gy)
            if w * h > 0 and max(iw, 0) * max(ih, 0) / (w * h) > min_ioa:
                return True
        return False

    return [r for r in rows if not inside(r)]


def read_gt(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2) if path.stat().st_size else np.zeros((0, 9))


def write_rows(path: Path, rows: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(",".join(f"{v:g}" for v in r) + "\n" for r in rows))


def score(gt_dir: Path, tracker_dir: Path) -> dict:
    """Score every sequence of `gt_dir` (`<seq>/gt/gt.txt`) against `tracker_dir/<seq>.txt`.

    Returns {"combined": {...}, "sequences": {seq: {...}}} with HOTA, IDF1, MOTA, recall,
    precision in % and IDSW, FP, FN, Frag as counts.
    """
    import trackers.eval.evaluate as ev
    from trackers.io import mot as motio

    load = motio.load_mot_file
    original = ev.load_mot_file
    ev.load_mot_file = lambda p: {} if Path(p).stat().st_size == 0 else load(p)  # see module doc
    try:
        result = ev.evaluate_mot_sequences(
            gt_dir, tracker_dir, metrics=["CLEAR", "HOTA", "Identity"]
        )
    finally:
        ev.load_mot_file = original
    out = {"combined": _summary(result.aggregate)}
    out["sequences"] = {name: _summary(r) for name, r in result.sequences.items()}
    return out


def _summary(r) -> dict:
    def pct(x: float) -> float:  # trackers.eval reports fractions in [0, 1]
        return round(100 * float(x), 2)

    c, h, i = r.CLEAR, r.HOTA, r.Identity
    return {
        "HOTA": pct(h.HOTA), "IDF1": pct(i.IDF1), "MOTA": pct(c.MOTA),
        "recall": pct(c.CLR_Re), "precision": pct(c.CLR_Pr),
        "IDSW": int(c.IDSW), "FP": int(c.CLR_FP), "FN": int(c.CLR_FN), "Frag": int(c.Frag),
    }  # fmt: skip
