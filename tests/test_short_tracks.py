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
