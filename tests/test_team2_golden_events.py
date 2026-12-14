"""Team 2 golden events converter: rows become valid events the scorer reads back perfectly."""

import pytest

from evaluation.team2.golden_events import build_events, golden_event_clips, self_check

TYPES = {"unattended_object", "abandoned_object", "handoff", "taken_by_non_owner"}
CFG = {
    "defaults": {"event_match_tolerance_s": 2.0, "sample_fps": 10},
    "indicators": {t: {} for t in TYPES},
}


def _row(clip, type_="unattended_object", t0="10", t1="25"):
    return {"clip": clip, "type": type_, "t_start": t0, "t_end": t1, "note": "test"}


def test_golden_event_clips_are_b_plus_c():
    clips = golden_event_clips()
    assert len(clips) == 8
    assert len(set(clips)) == 8


def test_rows_become_events_that_score_perfectly():
    clip = golden_event_clips()[0]
    events = build_events([_row(clip), _row(clip, "abandoned_object", "12", "25")], TYPES, [clip])
    assert [e.type for e in events] == ["unattended_object", "abandoned_object"]
    assert all(e.video_id == clip and e.confidence == 1.0 for e in events)
    assert events[0].evidence.rule == "human_label"
    s = self_check(events, CFG)
    assert s["events"]["micro"]["f1"] == 1.0


@pytest.mark.parametrize(
    "row",
    [
        _row("not-a-golden-clip"),
        _row(None, type_="left_bag"),
        _row(None, t0="30", t1="20"),
        _row(None, t0="abc"),
    ],
)
def test_bad_rows_are_refused(row):
    clip = golden_event_clips()[0]
    if row["clip"] is None:
        row["clip"] = clip
    with pytest.raises(SystemExit):
        build_events([row], TYPES, [clip])
