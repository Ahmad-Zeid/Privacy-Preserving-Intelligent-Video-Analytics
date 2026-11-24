"""Placeholder ownership + abandoned_object rules on tiny synthetic tracks (no models)."""

from pathlib import Path

import yaml

from behavior.events.abandoned import abandoned_events
from behavior.ownership.nearest_person import compute_ownership
from contracts.schemas import Track, TracksFrame

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = yaml.safe_load((CONFIGS / "behavior_skeleton.yaml").read_text())
IND = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())["indicators"]
FPS = 10
PERSON_H = 170  # px, so 100 px = 1 m


def _scene(seconds: float, person_x) -> list[TracksFrame]:
    """A bag resting at x=500 next to person #1, whose x position is person_x(t) (None = gone)."""
    frames = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        tracks = [Track(track_id=2, cls="backpack", bbox=(490, 300, 520, 330), score=0.9)]
        x = person_x(t)
        if x is not None:
            box = (x - 30, 330 - PERSON_H, x + 30, 330)
            tracks.append(Track(track_id=1, cls="person", bbox=box, score=0.9))
        frames.append(TracksFrame(video_id="synthetic", frame=i, t=t, tracks=tracks))
    return frames


def _states(frames):
    return [fr.objects[0].state for fr in compute_ownership(frames, CFG, IND)]


def test_owner_is_nearest_person_and_stays_attended():
    own = compute_ownership(_scene(30, lambda t: 560), CFG, IND)  # stays 0.6 m away
    assert {o.owner_track_id for fr in own for o in fr.objects} == {1}
    assert {o.state for fr in own for o in fr.objects} == {"attended"}
    assert abandoned_events(own, IND) == []


def test_owner_leaves_view_triggers_one_abandoned_event():
    leave_at = 5.0
    frames = _scene(30, lambda t: 560 if t < leave_at else None)
    own = compute_ownership(frames, CFG, IND)
    states = _states(frames)
    assert "unattended" in states and states[-1] == "abandoned"
    (ev,) = abandoned_events(own, IND)
    assert ev.type == "abandoned_object" and ev.persons == [1] and ev.objects == [2]
    assert abs(ev.t_start - leave_at) <= 1.5  # within the owner-flicker grace period
    assert ev.t_end > ev.t_start + IND["abandoned_object"]["min_duration_s"]


def test_short_absence_does_not_fire():
    frames = _scene(30, lambda t: None if 5 <= t < 10 else 560)  # gone 5 s < min_duration
    assert abandoned_events(compute_ownership(frames, CFG, IND), IND) == []


def test_no_one_near_new_bag_means_unknown_owner():
    frames = _scene(5, lambda t: 2000)  # 15 m away when the bag first appears
    assert set(_states(frames)) == {"unknown"}
