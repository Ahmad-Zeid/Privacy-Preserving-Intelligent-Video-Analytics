"""Video-local return labels and event text. No model, media or codec required."""

import numpy as np
import pytest

from contracts.schemas import Event, OwnershipFrame, Track, TracksFrame

pytest.importorskip("cv2")

from serving.pipeline import render  # noqa: E402


def test_return_marker_uses_last_sighting_and_expires(monkeypatch):
    labels = []
    monkeypatch.setattr(render, "_badge", lambda img, text, *args: labels.append(text))
    last, returns = {}, {}
    person = Track(track_id=0, cls="person", bbox=(40, 20, 90, 160), score=1)
    for time in (0, 2, 15, 16, 18):
        tf = TracksFrame(video_id="v", frame=time * 10, t=time, tracks=[person])
        of = OwnershipFrame(video_id="v", t=time, objects=[])
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        out = render._draw(frame, tf, of, [], last, returns, 3, 0, 18, 26)
        assert out.shape == (386, 640, 3)
    assert labels == ["P0", "P0", "P0  BACK AFTER 13.0s", "P0  BACK AFTER 13.0s", "P0"]


def test_zone_alert_does_not_invent_a_bag_or_owner():
    event = Event(
        video_id="v",
        event_id="e",
        type="restricted_zone_entry",
        persons=[7],
        zone="west",
        t_start=1,
        t_end=2,
        confidence=1,
        evidence={"rule": "zone"},
    )
    assert render._event_text(event) == "RESTRICTED ZONE ENTRY   P7   west"


def test_badge_stays_inside_frame_and_avoids_previous_badge():
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    occupied = []
    for text in ("B20 / P2  ATTENDED", "B30 / P3  CARRIED"):
        render._badge(img, text, (290, 30, 320, 180), render.PERSON, 0.5, occupied, True)
    assert all(0 <= x < r <= 320 and 0 <= y < b <= 180 for x, y, r, b in occupied)
    assert occupied[1][3] <= occupied[0][1]
