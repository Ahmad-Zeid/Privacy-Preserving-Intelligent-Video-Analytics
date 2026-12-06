"""Re-ID re-linking on top of ByteTrack. CPU only; a fake embedder replaces DINOv2 (no download)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

sv = pytest.importorskip("supervision")

from perception.tracking.reid_relink import ReidRelinker  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/perception.yaml").read_text())
REID = CFG["tracking"]["reid"]


class ColourEmbedder:
    """Appearance = mean colour of the crop: same colour -> similarity 1."""

    def embed(self, crops):
        f = np.array([c.reshape(-1, 3).mean(0) for c in crops], dtype=np.float32) + 1e-3
        return f / np.linalg.norm(f, axis=1, keepdims=True)


def frame_with(people):
    """people: list of (x, colour BGR). Each person is a 60x150 box of one colour."""
    img = np.zeros((300, 600, 3), np.uint8)
    for x, colour in people:
        img[50:200, x : x + 60] = colour
    return img


def tracked(ids_and_x, cls="person"):
    xyxy = np.array([[x, 50, x + 60, 200] for _, x in ids_and_x], dtype=float).reshape(-1, 4)
    d = sv.Detections(xyxy=xyxy, tracker_id=np.array([i for i, _ in ids_and_x], dtype=int))
    d.data["cls"] = np.array([cls] * len(ids_and_x))
    return d


RED, BLUE = (0, 0, 255), (255, 0, 0)


LOST_S = CFG["tracking"]["lost_track_seconds"]  # 3 s = 30 frames at 10 fps


def relinker(**overrides):
    cfg = REID | overrides
    return ReidRelinker(cfg, fps=10, min_lost_seconds=LOST_S, embedder=ColourEmbedder())


def hide(r, frames, visible=()):
    """Run `frames` frames in which only `visible` (id, x, colour) people are seen."""
    for _ in range(frames):
        r(tracked([(i, x) for i, x, _ in visible]), frame_with([(x, c) for _, x, c in visible]))


def test_person_who_comes_back_gets_their_old_id():
    r = relinker()
    for _ in range(5):  # person 1 (red) and person 2 (blue) visible
        r(tracked([(1, 100), (2, 300)]), frame_with([(100, RED), (300, BLUE)]))
    hide(r, 40, visible=[(2, 300, BLUE)])  # red hidden 4 s: ByteTrack (3 s memory) gave up
    # red person back, ByteTrack calls them 7
    out = r(tracked([(7, 120), (2, 300)]), frame_with([(120, RED), (300, BLUE)]))
    assert list(out.tracker_id) == [1, 2]
    assert r.links == [{"frame": 46, "new": 7, "old": 1, "sim": pytest.approx(1.0)}]


def test_no_relink_while_bytetrack_may_still_bring_the_person_back():
    # Dec 4, MEVA G423: a newcomer took a briefly hidden person's id, ByteTrack then revived the
    # hidden one, and two people shared one id for 27 s.
    r = relinker()
    hide(r, 5, visible=[(1, 100, RED)])
    hide(r, 10)  # red hidden only 1 s
    out = r(tracked([(7, 300)]), frame_with([(300, RED)]))  # red-looking newcomer
    assert list(out.tracker_id) == [7]
    out = r(tracked([(1, 100), (7, 300)]), frame_with([(100, RED), (300, RED)]))  # 1 is back
    assert list(out.tracker_id) == [1, 7]


def test_a_different_looking_person_keeps_their_new_id():
    r = relinker()
    hide(r, 5, visible=[(1, 100, RED)])
    hide(r, 40)
    out = r(tracked([(7, 120)]), frame_with([(120, BLUE)]))  # red gone, blue newcomer
    assert list(out.tracker_id) == [7] and r.links == []


def test_someone_still_visible_cannot_be_claimed():
    r = relinker()
    r(tracked([(1, 100)]), frame_with([(100, RED)]))
    out = r(tracked([(1, 100), (7, 300)]), frame_with([(100, RED), (300, RED)]))  # twin, both here
    assert list(out.tracker_id) == [1, 7]


def test_people_lost_too_long_ago_are_forgotten():
    r = relinker(max_lost_seconds=5.0)
    hide(r, 5, visible=[(1, 100, RED)])
    hide(r, 60)  # 6 s
    out = r(tracked([(7, 120)]), frame_with([(120, RED)]))
    assert list(out.tracker_id) == [7]


def test_bags_are_left_alone():
    r = relinker()
    r(tracked([(1, 100)], cls="backpack"), frame_with([(100, RED)]))
    hide(r, 40)
    out = r(tracked([(7, 120)], cls="backpack"), frame_with([(120, RED)]))
    assert list(out.tracker_id) == [7]
