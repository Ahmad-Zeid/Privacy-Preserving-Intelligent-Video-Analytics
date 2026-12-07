"""Offline tracklet stitching. CPU only; a fake embedder (mean colour) replaces DINOv2."""

from pathlib import Path

import numpy as np
import pytest
import yaml

sv = pytest.importorskip("supervision")

from perception.tracking.stitch import TrackletStitcher  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/perception.yaml").read_text())
STITCH = CFG["tracking"]["stitch"]
RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)


class ColourEmbedder:
    def embed(self, crops):
        f = np.array([c.reshape(-1, 3).mean(0) for c in crops], dtype=np.float32) + 1e-3
        return f / np.linalg.norm(f, axis=1, keepdims=True)


def stitcher(**overrides):
    return TrackletStitcher(STITCH | overrides, ["person"], 40, fps=10, embedder=ColourEmbedder())


def step(s, people, cls="person"):
    """people: list of (track id, x, colour); each person a 60x150 box at y 50-200."""
    img = np.zeros((300, 600, 3), np.uint8)
    for _, x, c in people:
        img[50:200, max(x, 0) : x + 60] = c
    xyxy = np.array([[x, 50, x + 60, 200] for _, x, _ in people], float).reshape(-1, 4)
    d = sv.Detections(xyxy=xyxy, tracker_id=np.array([i for i, _, _ in people], dtype=int))
    d.data["cls"] = np.array([cls] * len(people))
    s.observe(d if len(people) else None, img)


def run(s, story):
    """story: list of (frames, people)."""
    for frames, people in story:
        for _ in range(frames):
            step(s, people)
    return s.solve()


def test_person_who_leaves_and_comes_back_keeps_one_id():
    s = stitcher()
    remap = run(s, [(20, [(1, 100, RED), (2, 300, BLUE)]), (130, [(2, 300, BLUE)]),
                    (20, [(5, 120, RED), (2, 300, BLUE)])])  # fmt: skip
    assert remap == {5: 1}
    assert s.links[0]["old"] == 1 and s.links[0]["gap_frames"] == 131


def test_three_pieces_become_one_chain_with_the_first_id():
    s = stitcher()
    remap = run(s, [(10, [(1, 100, RED), (2, 300, BLUE)]), (40, [(2, 300, BLUE)]),
                    (10, [(4, 100, RED), (2, 300, BLUE)]), (40, [(2, 300, BLUE)]),
                    (10, [(9, 100, RED), (2, 300, BLUE)])])  # fmt: skip
    assert remap == {4: 1, 9: 1}


def test_pieces_on_screen_together_are_never_joined():
    remap = run(stitcher(), [(20, [(1, 100, RED), (2, 300, RED)])])
    assert remap == {}


def test_lookalike_crowd_raises_the_bar():
    # Person 1 leaves; a red piece starts later, but a red stranger (3) was on screen with person 1,
    # so red no longer tells people apart in this video.
    s = stitcher()
    remap = run(s, [(20, [(1, 100, RED), (3, 300, RED)]), (40, [(3, 300, RED)]),
                    (20, [(5, 120, RED), (3, 300, RED)])])  # fmt: skip
    assert remap == {}


def test_too_long_a_gap_is_not_joined():
    remap = run(stitcher(max_gap_seconds=5.0), [(20, [(1, 100, RED), (2, 300, BLUE)]),
                                                (60, [(2, 300, BLUE)]),
                                                (20, [(5, 100, RED), (2, 300, BLUE)])])  # fmt: skip
    assert remap == {}


def test_crops_cut_off_by_the_edge_are_left_out():
    # Person 1 is mostly seen at the picture's edge (x=-20: half outside) where the crop is green;
    # their uncut crops are red, like the later piece 5.
    s = stitcher()
    for _ in range(30):
        step(s, [(1, -20, GREEN), (2, 300, BLUE)])
    for _ in range(9):
        step(s, [(1, 100, RED), (2, 300, BLUE)])
    for _ in range(50):
        step(s, [(2, 300, BLUE)])
    for _ in range(20):
        step(s, [(5, 100, RED), (2, 300, BLUE)])
    assert s.solve() == {5: 1}


def test_small_boxes_and_other_classes_are_ignored():
    s = stitcher()
    for _ in range(10):
        step(s, [(7, 100, RED)], cls="backpack")
    assert s.tracklets == {} and s.solve() == {}


def test_rewrite_ids_keeps_tracks_jsonl_valid(tmp_path):
    import json
    import shutil

    from contracts.validate import validate_file
    from perception.run import rewrite_ids

    path = tmp_path / "tracks.jsonl"
    fixture = Path(__file__).resolve().parents[1] / "contracts/fixtures/tracks.sample.jsonl"
    shutil.copy(fixture, path)
    before = [json.loads(line) for line in path.open()]
    ids = sorted({t["track_id"] for r in before for t in r["tracks"]})
    rewrite_ids(path, {ids[-1]: ids[0]})
    validate_file("tracks", path)
    after = [json.loads(line) for line in path.open()]
    assert len(after) == len(before)
    assert ids[-1] not in {t["track_id"] for r in after for t in r["tracks"]}
