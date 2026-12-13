"""Active-learning frame scores: random, least-confident, teacher-student disagreement."""

import pytest

from perception.active_learning.strategies import (
    box_iou,
    disagreement,
    frame_disagreement,
    least_confident,
    random_scores,
)

FRAMES = ["a/0.jpg", "a/1.jpg", "b/0.jpg"]
BOX = [0, 0, 10, 10]


def dets(*boxes):
    """(box, score, label) tuples -> one frame's detections."""
    return {
        "boxes": [b for b, _, _ in boxes],
        "scores": [s for _, s, _ in boxes],
        "labels": [lab for _, _, lab in boxes],
    }


def test_random_is_repeatable_with_a_seed_and_changes_with_another():
    one = random_scores(FRAMES, seed=0)
    assert one == random_scores(list(reversed(FRAMES)), seed=0)  # order of the list doesn't matter
    assert one != random_scores(FRAMES, seed=1)
    assert set(one) == set(FRAMES)


def test_least_confident_peaks_at_one_half_and_takes_the_worst_box():
    preds = {
        "a/0.jpg": dets((BOX, 0.5, "person"), (BOX, 0.9, "person")),
        "a/1.jpg": dets((BOX, 0.9, "person")),
        "b/0.jpg": dets((BOX, 0.03, "handbag")),  # below min_score: not counted
    }
    got = least_confident(preds, FRAMES, min_score=0.05)
    assert got["a/0.jpg"] == pytest.approx(0.5)  # max(0.5, 0.1)
    assert got["a/1.jpg"] == pytest.approx(0.1)  # min(0.9, 0.1)
    assert got["b/0.jpg"] == 0.0


def test_least_confident_scores_a_frame_without_predictions_zero():
    assert least_confident({}, ["a/0.jpg"], min_score=0.0) == {"a/0.jpg": 0.0}


def test_iou_of_identical_half_overlapping_and_apart_boxes():
    iou = box_iou([BOX], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert iou[0].tolist() == pytest.approx([1.0, 50 / 150, 0.0])


def test_disagreement_is_zero_when_both_agree_or_both_see_nothing():
    same = dets((BOX, 0.9, "person"), ([20, 20, 30, 40], 0.8, "backpack"))
    assert frame_disagreement(same, same, iou=0.5) == 0.0
    assert frame_disagreement(dets(), dets(), iou=0.5) == 0.0


def test_disagreement_is_one_when_only_one_side_sees_something():
    seen = dets((BOX, 0.9, "person"))
    assert frame_disagreement(seen, dets(), iou=0.5) == 1.0
    assert frame_disagreement(dets(), seen, iou=0.5) == 1.0


def test_same_place_but_another_class_is_not_a_match():
    teacher = dets((BOX, 0.9, "handbag"))
    student = dets((BOX, 0.9, "backpack"))
    assert frame_disagreement(teacher, student, iou=0.5) == 1.0


@pytest.mark.parametrize(("shift", "matched"), [(3, True), (4, False)])
def test_matching_needs_iou_of_at_least_the_threshold(shift, matched):
    # 10x10 boxes shifted by 3 px: IoU 70/130 = 0.54; by 4 px: 60/140 = 0.43
    teacher = dets((BOX, 0.9, "person"))
    student = dets(([shift, 0, 10 + shift, 10], 0.9, "person"))
    assert frame_disagreement(teacher, student, iou=0.5) == (0.0 if matched else 1.0)


def test_disagreement_is_one_minus_f1():
    # teacher: 2 people; student: finds 1 of them and 1 false alarm -> TP 1, FP 1, FN 1, F1 0.5
    teacher = dets((BOX, 0.9, "person"), ([50, 50, 60, 60], 0.9, "person"))
    student = dets((BOX, 0.8, "person"), ([80, 80, 90, 90], 0.7, "person"))
    assert frame_disagreement(teacher, student, iou=0.5) == pytest.approx(0.5)


def test_matching_is_one_to_one_and_finds_the_best_pairing():
    # IoU: s1-t1 0.82, s1-t2 0.67, s2-t1 0.67, s2-t2 0.33. Taking the best pair first (s1-t1) leaves
    # s2 with only t2 (< 0.5): 1 match. The best pairing is s1-t2 and s2-t1: 2 matches.
    teacher = dets(([0, 0, 10, 10], 0.9, "person"), ([3, 0, 13, 10], 0.9, "person"))
    student = dets(([1, 0, 11, 10], 0.9, "person"), ([-2, 0, 8, 10], 0.9, "person"))
    assert frame_disagreement(teacher, student, iou=0.5) == 0.0


THRESHOLDS = {"person": 0.5, "backpack": 0.2, "handbag": 0.2, "suitcase": 0.2}


def test_disagreement_drops_student_boxes_below_their_class_threshold():
    teacher = {"a/0.jpg": dets((BOX, 0.9, "person")), "b/0.jpg": dets((BOX, 0.9, "handbag"))}
    student = {"a/0.jpg": dets((BOX, 0.3, "person")), "b/0.jpg": dets((BOX, 0.3, "handbag"))}
    frames = ["a/0.jpg", "b/0.jpg", "c/0.jpg"]
    got = disagreement(teacher, student, frames, iou=0.5, student_threshold=THRESHOLDS)
    # 0.3 is below the person bar (0.5) but above the bag bar (0.2); c: neither has boxes
    assert got == {"a/0.jpg": 1.0, "b/0.jpg": 0.0, "c/0.jpg": 0.0}


def test_disagreement_needs_a_threshold_for_every_class_it_sees():
    student = {"a/0.jpg": dets((BOX, 0.9, "bottle"))}
    with pytest.raises(ValueError, match="bottle"):
        disagreement({}, student, ["a/0.jpg"], iou=0.5, student_threshold=THRESHOLDS)


def test_config_thresholds_match_the_pipeline_tracker():
    import yaml

    from perception.labeling.sam3_labels import REPO

    cfg = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
    assert cfg["disagreement"]["student_threshold"] == THRESHOLDS
    assert set(THRESHOLDS) == set(cfg["classes"])
