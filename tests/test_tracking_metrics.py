"""Tracking scores on golden B (P4). CPU only, tiny synthetic MOT files, no downloads."""

import numpy as np
import pytest

from evaluation.team1.tracking_metrics import drop_ignored, mot_rows, write_rows


def test_mot_rows_keep_labeled_frames_scale_and_shift_ids():
    boxes = [(10, 0, np.array([30, 60, 90, 180]), 0.9), (13, 0, np.array([0, 0, 3, 3]), 0.5)]
    rows = mot_rows(boxes, {10: 1, 16: 2}, scale=2 / 3)
    assert rows == [[1, 1, 20.0, 40.0, 40.0, 80.0, 0.9, -1, -1, -1]]


def test_drop_ignored_removes_every_box_mostly_inside_an_ignore_box():
    gt = [[1, 5, 100, 100, 50, 50, 0, 8, 1]]  # ignore box, frame 1
    boxes = [(1, 1, 105, 105, 20), (1, 2, 110, 110, 20), (1, 3, 140, 140, 40), (2, 1, 105, 105, 20)]
    rows = [[f, i, x, y, s, s, 1, -1, -1, -1] for f, i, x, y, s in boxes]
    kept = drop_ignored(rows, gt)
    assert [(r[0], r[1]) for r in kept] == [(1, 3), (2, 1)]


def _sequence(root, name, gt_rows):
    d = root / "gt" / name
    write_rows(d / "gt" / "gt.txt", gt_rows)
    (d / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=5\nseqLength=3\n"
        "imWidth=100\nimHeight=100\nimExt=.jpg\n"
    )


def test_score_handles_a_perfect_tracker_and_empty_files(tmp_path):
    pytest.importorskip("trackers")
    from evaluation.team1.tracking_metrics import score

    person = [[f, 1, 10, 10, 20, 40, 1, 1, 1] for f in (1, 2, 3)]
    _sequence(tmp_path, "a", person)  # one person in 3 frames
    _sequence(tmp_path, "b", [])  # nothing labeled
    perfect = tmp_path / "perfect"
    write_rows(perfect / "a.txt", [[f, 7, 10, 10, 20, 40, 1, -1, -1, -1] for f in (1, 2, 3)])
    write_rows(perfect / "b.txt", [])
    blind = tmp_path / "blind"  # found nothing anywhere
    write_rows(blind / "a.txt", [])
    write_rows(blind / "b.txt", [])

    good = score(tmp_path / "gt", perfect)["combined"]
    assert good["IDF1"] == 100 and good["MOTA"] == 100 and good["FP"] == 0
    bad = score(tmp_path / "gt", blind)["combined"]
    assert bad["IDF1"] == 0 and bad["recall"] == 0 and bad["FN"] == 3


def test_variant_overrides_merge_nested_keys_and_replace_empty_dicts():
    from perception.tracking.eval_golden_b import deep_merge, labeled_frames

    base = {"stitch": {"enabled": True, "min_margin": 0.2}, "group_overrides": {"bag": {"x": 1}}}
    out = deep_merge(base, {"stitch": {"enabled": False}, "group_overrides": {}})
    assert out == {"stitch": {"enabled": False, "min_margin": 0.2}, "group_overrides": {}}
    assert base["stitch"]["enabled"] is True  # base untouched
    window = {"start_s": "10", "end_s": "11", "sample_fps": "5"}
    assert labeled_frames(300, 30.0, window) == {300: 1, 306: 2, 312: 3, 318: 4, 324: 5}


def test_simulated_outages_preserve_all_source_frames_and_have_no_detections():
    from perception.tracking.eval_golden_b import interrupt

    frames = [(i, object(), [i]) for i in range(6)]
    assert interrupt(frames, 0) is frames
    interrupted = interrupt(frames, 4)
    assert len(interrupted) == 14
    assert [row for row in interrupted if row[0] is not None] == frames
    assert interrupted[2:6] == interrupted[8:12] == [(None, None, [])] * 4
    with pytest.raises(ValueError, match="non-negative"):
        interrupt(frames, -1)
