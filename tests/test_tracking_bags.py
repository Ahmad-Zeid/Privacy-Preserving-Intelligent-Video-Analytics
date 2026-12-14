"""Clip-local bag recovery. No media, downloads or learned model required."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.tracking.bags import BagContinuity, Box

TRACKING = yaml.safe_load((Path(__file__).parents[1] / "configs/perception.yaml").read_text())[
    "tracking"
]
CFG = TRACKING["bag_continuity"]
BAG = Box("backpack", (0, 0, 20, 20), 0.8)
WEAK = Box("backpack", BAG.xyxy, 0.25)
OTHER = Box("handbag", BAG.xyxy, 0.9)
AWAY = Box("backpack", (30, 0, 50, 20), 0.9)


def feed(bags, tid, box=BAG, n=5):
    for _ in range(n):
        bags.observe([(tid, box)])


def test_backfill_preserves_each_measurement_and_waits_for_confirmation():
    bags = BagContinuity(CFG, 10, 5)
    bags.observe([])
    path = [Box("backpack", (x, 0, x + 20, 20), 0.25) for x in range(4)]
    for box in path:
        bags.observe([(-1, box)])
    assert not bags.recovered
    bags.observe([(7, BAG)])
    assert bags.recovered == {i: [(7, b)] for i, b in enumerate(path, 2)}
    feed(bags, 7)
    assert len(bags.recovered) == 4
    assert not BagContinuity(CFG, 10, 5).tracks


@pytest.mark.parametrize("middle", [[], [(1, BAG)], [(-1, OTHER)], [(-1, AWAY)], [(-1, BAG)] * 2])
def test_cancel_whole_path_when_a_step_is_missing_claimed_or_ambiguous(middle):
    bags = BagContinuity(CFG, 10, 5)
    feed(bags, -1, n=2)
    bags.observe(middle)
    bags.observe([(-1, BAG)])
    bags.observe([(2, BAG)])
    assert not bags.recovered


def test_one_pending_box_cannot_seed_two_tracks():
    bags = BagContinuity(CFG, 10, 5)
    feed(bags, -1, n=4)
    bags.observe([(2, BAG), (3, BAG)])
    assert not bags.recovered


def test_persistent_weak_evidence_cannot_extend_or_join_a_track():
    bags = BagContinuity(CFG, 10, 5)
    feed(bags, -1, WEAK, n=4)
    feed(bags, 1, WEAK)
    bags.observe([])
    feed(bags, 2)
    bags.observe([])
    feed(bags, 3, WEAK)
    assert not bags.recovered and not bags.solve()


@pytest.mark.parametrize("fps", [5, 10])
def test_stationary_chain_has_one_id_up_to_time_limit(fps):
    bags = BagContinuity(CFG, fps, 5)
    for tid in [4, 1, 7, 9]:
        if tid != 4:
            for _ in range(round(fps * CFG["max_gap_seconds"]) - 1 + (tid == 9)):
                bags.observe([])
        feed(bags, tid)
    assert bags.solve() == {1: 4, 7: 4}
    assert bags.solve() == {1: 4, 7: 4}
    assert len(bags.links) == 2
    assert not bags.recovered


@pytest.mark.parametrize("reason", ["motion", "class", "short", "overlap", "rival", "disabled"])
def test_reject_unsafe_or_disabled_joins(reason):
    bags = BagContinuity(CFG | {"join_stationary": reason != "disabled"}, 10, 5)
    feed(bags, 1)
    if reason == "motion":
        bags.observe([(1, AWAY)])
        bags.observe([(1, BAG)])
    bags.observe([(3, Box("backpack", (7, 0, 27, 20), 0.7))] if reason == "rival" else [])
    if reason == "overlap":
        bags.observe([(1, BAG), (2, BAG)])
    feed(bags, 2, OTHER if reason == "class" else BAG, n=4 if reason == "short" else 5)
    assert not bags.solve()


def test_tracker_and_jsonl_agree_with_evaluator_after_an_interruption(tmp_path):
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    pytest.importorskip("cv2")
    from contracts.validate import validate_file
    from perception.run import rewrite_ids
    from perception.tracking.eval_golden_b import track
    from perception.tracking.grouped_bytetrack import GroupedTracker

    cfg = TRACKING | {"stitch": {"enabled": False}, "reid": {"enabled": False}}
    tracker = GroupedTracker(cfg, fps=10)
    path = tmp_path / "tracks.jsonl"
    frames = []
    with path.open("w") as file:
        for i in range(40):
            visible = i < 10 or i >= 30
            det = sv.Detections(
                xyxy=np.asarray([BAG.xyxy] if visible else []).reshape(-1, 4).astype(float),
                confidence=np.full(int(visible), BAG.score),
                data={"cls": np.array(["backpack"] * int(visible), dtype=object)},
            )
            frames.append((100 + 3 * i, None, det))
            d = tracker(det)
            tracks = (
                []
                if d is None
                else [
                    dict(track_id=int(d.tracker_id[0]), cls=BAG.cls, bbox=BAG.xyxy, score=BAG.score)
                ]
            )
            print(
                json.dumps(dict(video_id="demo", frame=100 + 3 * i, t=i / 10, tracks=tracks)),
                file=file,
            )
    bags = tracker.bags
    rewrite_ids(path, bags.solve(), recovered=bags.recovered)
    validate_file("tracks", path)
    rows, links = track(frames, 10, cfg, None)
    assert len(links) == 1 and len(rows) == 20 and len({t for _, t, *_ in rows}) == 1
    actual = [
        (r["frame"], t["track_id"])
        for r in map(json.loads, path.read_text().splitlines())
        for t in r["tracks"]
    ]
    assert actual == [(f, t) for f, t, *_ in rows]
    assert all(f < 130 or f >= 190 for f, _ in actual)
    base, _ = track(frames, 10, cfg | {"bag_continuity": None}, None)
    assert len({t for _, t, *_ in base}) == 2 and len(base) < len(rows)


def test_eval_only_runs_available_variants():
    from perception.tracking.eval_golden_b import available_variants

    fine = {"+bag_continuity": {"reid_weights": "finetuned"}}
    both = {"bytetrack": {}, **fine}
    assert available_variants(both, None) == {"bytetrack": {}}
    assert available_variants(both, "model.pth") == both
    with pytest.raises(ValueError, match="--finetuned-weights"):
        available_variants(fine, None)
