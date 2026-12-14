"""Duplicate-box removal before ByteTrack. CPU only, no downloads."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.tracking.grouped_bytetrack import keep_non_duplicates

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/perception.yaml").read_text())


def test_one_object_drawn_twice_keeps_the_more_confident_box():
    xyxy = np.array([[100, 100, 200, 200], [101, 100, 200, 201], [400, 100, 500, 200]], float)
    keep = keep_non_duplicates(xyxy, np.array([0.6, 0.9, 0.8]), 0.9)
    assert keep.tolist() == [1, 2]


def test_people_standing_close_both_stay():
    xyxy = np.array([[100, 100, 200, 300], [120, 100, 220, 300]], float)  # IoU 0.67
    assert keep_non_duplicates(xyxy, np.array([0.9, 0.8]), 0.9).tolist() == [0, 1]


def test_no_confidence_and_tiny_inputs():
    assert keep_non_duplicates(np.zeros((0, 4)), None, 0.9).tolist() == []
    two = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    assert keep_non_duplicates(two, None, 0.9).tolist() == [0]


def test_grouped_tracker_gives_a_doubled_bag_one_id():
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    from perception.tracking.grouped_bytetrack import GroupedTracker

    tracker = GroupedTracker(CFG["tracking"], fps=10)
    ids = set()
    for _ in range(5):
        det = sv.Detections(
            xyxy=np.array([[100, 100, 160, 160], [101, 100, 160, 161]], float),
            confidence=np.array([0.9, 0.85]),
        )
        det.data["cls"] = np.array(["backpack", "backpack"])
        out = tracker(det)
        if out is not None:
            ids |= set(out.tracker_id.tolist())
    assert len(ids) == 1


def test_group_overrides_let_weak_bags_start_tracks_but_not_weak_people():
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    from perception.tracking.grouped_bytetrack import GroupedTracker

    tracker = GroupedTracker(CFG["tracking"], fps=10)
    seen = set()
    for _ in range(8):
        det = sv.Detections(
            xyxy=np.array([[100, 100, 130, 130], [300, 50, 360, 200]], float),
            confidence=np.array([0.25, 0.25]),  # a weak bag and a weak person
        )
        det.data["cls"] = np.array(["backpack", "person"])
        out = tracker(det)
        if out is not None:
            seen |= set(out.data["cls"].tolist())
    assert seen == {"backpack"}


def test_group_overrides_for_an_unknown_group_are_refused():
    pytest.importorskip("trackers")
    from perception.tracking.grouped_bytetrack import GroupedTracker

    bad = CFG["tracking"] | {"group_overrides": {"bike": {"track_activation_threshold": 0.1}}}
    with pytest.raises(ValueError, match="unknown groups"):
        GroupedTracker(bad, fps=10)


def test_duplicate_iou_can_differ_per_group():
    """One bag boxed twice as two kinds (IoU ~0.6) is one bag; two people at IoU ~0.6 stay two."""
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    from perception.tracking.grouped_bytetrack import GroupedTracker

    cfg = CFG["tracking"] | {
        "group_overrides": {"bag": {"track_activation_threshold": 0.2,
                                    "high_conf_det_threshold": 0.2, "duplicate_iou": 0.5}},
    }  # fmt: skip
    tracker = GroupedTracker(cfg, fps=10)
    ids = {"bag": set(), "person": set()}
    for _ in range(5):
        det = sv.Detections(
            xyxy=np.array(
                [
                    [100, 100, 160, 160],
                    [100, 100, 160, 200],  # bag: IoU 0.6
                    [300, 50, 360, 250],
                    [300, 50, 360, 383],
                ],  # people: IoU 0.6
                float,
            ),  # fmt: skip
            confidence=np.array([0.3, 0.25, 0.9, 0.9]),
        )
        det.data["cls"] = np.array(["handbag", "suitcase", "person", "person"])
        out = tracker(det)
        if out is not None:
            for t, c in zip(out.tracker_id, out.data["cls"], strict=True):
                ids["person" if c == "person" else "bag"].add(int(t))
    assert len(ids["bag"]) == 1
    assert len(ids["person"]) == 2


@pytest.mark.parametrize("fps", [5, 10, 15, 30])
@pytest.mark.parametrize("seconds, reconnect", [(2, True), (4, False)])
def test_memory_is_in_seconds_at_any_sample_rate(fps, seconds, reconnect):
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    from perception.tracking.grouped_bytetrack import GroupedTracker

    tracker = GroupedTracker(CFG["tracking"] | {"lost_track_seconds": 3}, fps)
    person = sv.Detections(
        xyxy=np.array([[10, 10, 50, 150]], float),
        confidence=np.array([0.9]),
        data={"cls": np.array(["person"])},
    )

    def visible():
        tracker(person)
        return tracker(person).tracker_id[0]

    first = visible()
    for _ in range(seconds * fps):
        assert tracker(person[:0]) is None
    assert (visible() == first) == reconnect
