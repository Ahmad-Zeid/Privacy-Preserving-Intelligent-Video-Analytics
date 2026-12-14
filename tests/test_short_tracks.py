"""Ghost tracks (an id seen for a moment in the whole clip) are dropped from tracks.jsonl."""

import json

from contracts.schemas import TracksFrame
from perception.tracking.short_tracks import short_track_ids

GROUPS = {"person": ["person"], "bag": ["backpack", "handbag", "suitcase"]}


def test_short_people_dropped_bags_and_long_people_kept():
    seen = [(1, "person")] * 20 + [(28, "person")] + [(7, "backpack")] * 2 + [(9, "person")] * 5
    assert short_track_ids(seen, {"person": 0.5}, GROUPS, fps=10) == {28}  # 5 frames = 0.5 s: kept


def test_off_when_not_configured():
    assert short_track_ids([(28, "person")], None, GROUPS, fps=10) == set()
    assert short_track_ids([(28, "person")], {}, GROUPS, fps=10) == set()


def test_rewrite_drops_ids_and_keeps_empty_frames(tmp_path):
    import pytest

    pytest.importorskip("cv2")
    from perception.run import rewrite_ids

    path = tmp_path / "tracks.jsonl"
    box = {"cls": "person", "bbox": [0, 0, 10, 20], "score": 0.9}
    lines = [
        TracksFrame(video_id="v", frame=0, t=0.0, tracks=[{"track_id": 5, **box},
                                                          {"track_id": 28, **box}]),
        TracksFrame(video_id="v", frame=3, t=0.1, tracks=[{"track_id": 28, **box}]),
    ]  # fmt: skip
    path.write_text("".join(r.model_dump_json() + "\n" for r in lines))
    rewrite_ids(path, {5: 1}, drop={28})
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert [[t["track_id"] for t in r["tracks"]] for r in recs] == [[1], []]


def test_duplicate_pose_requires_the_same_stronger_body_on_every_frame():
    from perception.tracking.short_tracks import duplicate_person_ids

    cfg = {"min_score": 0.3, "min_joints": 6, "max_distance": 0.05}

    def person(tid, score, dx=0, joints=12):
        # Different head positions cannot prevent a duplicate match.
        points = [(100 * tid, 0, 1)] * 5 + [(dx, i, float(i < joints)) for i in range(12)]
        return dict(track_id=tid, cls="person", score=score, bbox=[0, 0, 40, 100], kpts=points)

    a, weak = person(1, 0.9), person(2, 0.6, dx=3)
    pair = [a, weak]
    assert duplicate_person_ids([pair, [], pair], cfg) == {2}
    assert duplicate_person_ids([pair], None) == set()
    assert duplicate_person_ids([pair, [weak]], cfg) == set()
    assert duplicate_person_ids([pair, [weak, person(3, 0.9)]], cfg) == set()
    assert duplicate_person_ids([pair, [a, person(2, 0.9)]], cfg) == set()
    assert duplicate_person_ids([pair, [a, person(2, 0.6, dx=10)]], cfg) == set()
    assert duplicate_person_ids([pair, [a, person(2, 0.6, joints=5)]], cfg) == set()
    assert duplicate_person_ids([pair, [a, weak | {"kpts": None}]], cfg) == set()
    assert duplicate_person_ids([[a, weak | {"cls": "backpack"}]], cfg) == set()


def test_same_body_merges_newer_id_into_older_only_for_one_body_handing_over():
    from perception.tracking.short_tracks import same_body_merges

    cfg = dict(min_shared_seconds=0.3, min_contained=0.9, min_share=0.9,
               min_score=0.3, min_joints=6, max_distance=0.05)  # fmt: skip

    def person(tid, box, dx=0):
        points = [(0, 0, 1)] * 5 + [(10 + dx, 10 + 5 * i, 1.0) for i in range(12)]
        return dict(track_id=tid, cls="person", score=0.8, bbox=box, kpts=points)

    full, part = [0, 0, 40, 100], [0, 0, 40, 60]
    hand_over = (
        [[person(3, full)]] + [[person(3, full), person(29, part)]] * 4 + [[person(29, full)]]
    )
    assert same_body_merges(hand_over, cfg, fps=10) == {29: 3}
    assert same_body_merges(hand_over, None, fps=10) == {}
    assert same_body_merges(hand_over[:3], cfg, fps=10) == {}  # 2 shared frames < 0.3 s
    assert same_body_merges(hand_over[:-1] + [[person(3, full)]], cfg, fps=10) == {}  # old outlives
    apart = (
        [[person(3, full)]]
        + [[person(3, full), person(29, part, dx=20)]] * 4
        + [[person(29, full)]]
    )
    assert same_body_merges(apart, cfg, fps=10) == {}  # joints disagree: two people
    crowd = [f + [person(40, [0, 0, 40, 90])] for f in hand_over]
    assert same_body_merges(crowd, cfg, fps=10) == {}  # 29 sits inside two people
