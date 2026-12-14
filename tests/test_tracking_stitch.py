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


def test_old_behaviour_when_new_steps_are_off():
    off = {"max_overlap_seconds": 0.0, "near": {"enabled": False}, "split": {"enabled": False}}
    s = stitcher(**off)
    # an id that jumps from a red to a blue person is left as it is
    run(s, [(40, [(1, 100, RED)]), (40, [(1, 300, BLUE)])])
    assert s.cuts == [] and s.relabel(1, 1) == s.relabel(1, 80) == 1


def test_id_that_jumps_to_another_person_is_cut():
    s = stitcher()
    run(s, [(40, [(1, 100, RED), (2, 400, GREEN)]), (40, [(1, 300, BLUE), (2, 400, GREEN)])])
    assert len(s.cuts) == 1 and s.cuts[0]["id"] == 1
    assert s.relabel(1, 10) == 1 and s.relabel(1, 70) not in (1, 2)
    assert s.relabel(2, 70) == 2


def test_cut_lets_the_right_pieces_join():
    # Id 1 is a red person, then jumps to a blue one; the red person comes back as id 5. Before
    # cutting, id 1 was "on screen with" nobody red, but it held blue too: the red-red join needs
    # the cut to be clean, and the blue piece must not join red.
    s = stitcher()
    run(s, [(40, [(1, 100, RED)]), (40, [(1, 300, BLUE)]), (40, []), (20, [(5, 100, RED)])])
    assert s.relabel(5, 125) == 1
    assert s.relabel(1, 60) != 1


def test_piece_that_starts_where_another_ended_is_joined_despite_lookalikes():
    # A red stranger (3) is always on screen, so the look alone cannot join 1 and 2; but 2 starts
    # right where 1 ended, a moment later: the tracker lost a person who never left.
    s = stitcher()
    run(s, [(20, [(1, 100, RED), (3, 400, RED)]), (5, [(3, 400, RED)]),
            (20, [(2, 105, RED), (3, 400, RED)])])  # fmt: skip
    assert s.relabel(2, 30) == 1 and s.links[0]["by"] == "place"
    assert s.relabel(3, 30) == 3


def test_piece_far_away_or_much_later_is_not_joined_by_place():
    s = stitcher()
    run(s, [(20, [(1, 100, RED), (3, 400, RED)]), (5, [(3, 400, RED)]),
            (20, [(2, 250, RED), (3, 400, RED)])])  # fmt: skip
    assert s.relabel(2, 30) == 2
    s = stitcher()
    run(s, [(20, [(1, 100, RED), (3, 400, RED)]), (40, [(3, 400, RED)]),
            (20, [(2, 100, RED), (3, 400, RED)])])  # fmt: skip
    assert s.relabel(2, 70) == 2


def test_short_overlap_is_a_hand_over():
    # For one frame the tracker shows the old (1) and the new (2) id of one person.
    story = [(20, [(1, 100, RED), (9, 400, BLUE)]),
             (1, [(1, 100, RED), (2, 100, RED), (9, 400, BLUE)]),
             (20, [(2, 100, RED), (9, 400, BLUE)])]  # fmt: skip
    s = stitcher()
    run(s, story)
    assert s.relabel(2, 30) == 1
    s = stitcher(max_overlap_seconds=0.0, near={"enabled": False})
    run(s, story)
    assert s.relabel(2, 30) == 2


def test_rewrite_ids_relabel_keeps_one_box_per_id(tmp_path):
    import json

    from contracts.validate import validate_file
    from perception.run import rewrite_ids

    def track(tid, x, score):
        return {"track_id": tid, "cls": "person", "bbox": [x, 0, x + 10, 30], "score": score}

    rows = [{"video_id": "v", "frame": 0, "t": 0.0, "tracks": [track(1, 0, 0.9)]},
            {"video_id": "v", "frame": 3, "t": 0.1, "tracks": [track(1, 0, 0.6), track(2, 1, 0.8)]},
            {"video_id": "v", "frame": 6, "t": 0.2, "tracks": [track(2, 2, 0.9)]}]  # fmt: skip
    path = tmp_path / "tracks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rewrite_ids(path, {}, relabel=lambda tid, frame: 1)
    validate_file("tracks", path)
    after = [json.loads(line)["tracks"] for line in path.open()]
    assert [[(t["track_id"], t["score"]) for t in r] for r in after] == [[(1, 0.9)], [(1, 0.8)],
                                                                       [(1, 0.9)]]  # fmt: skip


def test_strongest_match_does_not_skip_a_valid_middle_visit():
    # The first and last views are identical. Both also clear the bar for the middle view.
    s = stitcher()
    story = [
        (15, [(1, 100, RED)]),
        (120, []),
        (15, [(4, 200, (0, 100, 255))]),
        (120, []),
        (15, [(8, 300, RED)]),
    ]
    assert run(s, story) == {4: 1, 8: 1}
    assert {(link["old"], link["new"]) for link in s.links} == {(1, 4), (4, 8)}


def test_disjoint_boxes_even_for_one_frame_are_two_people():
    s = stitcher()
    # Even close enough for a place match (65 pixels < half a box height).
    story = [
        (15, [(1, 100, RED)]),
        (1, [(1, 100, RED), (2, 165, RED)]),
        (15, [(2, 165, RED)]),
    ]
    assert run(s, story) == {}


def test_new_piece_cannot_take_a_bags_id():
    s = stitcher()
    step(s, [(2, 200, GREEN)], cls="backpack")
    run(s, [(40, [(1, 100, RED)]), (40, [(1, 300, BLUE)])])
    assert s.relabel(1, 75) > 2
    assert s.relabel(2, 1) == 2


def test_return_at_same_spot_requires_agreement_in_both_halves():
    # A similar bystander blocks the usual 0.20 margin. Both halves of each long
    # piece must prefer the return to the bystander, even after a long absence.
    rival = (0, 120, 255)
    start = [(42, [(1, 100, RED), (2, 300, rival)]), (120, [])]
    assert run(stitcher(), start + [(42, [(3, 110, RED)])]) == {3: 1}
    assert run(stitcher(), start + [(42, [(3, 450, RED)])]) == {}
    assert run(stitcher(), start + [(15, [(3, 110, RED)])]) == {}
    mixed = [(21, [(3, 110, rival)]), (21, [(3, 110, RED)])]
    assert run(stitcher(), start + mixed) == {}


def test_long_return_never_breaks_a_tie_between_identical_people():
    story = [(42, [(1, 100, RED), (2, 300, RED)]), (120, []), (42, [(3, 110, RED)])]
    assert run(stitcher(), story) == {}
