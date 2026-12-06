"""Missed-head rate (P3): coverage, proxy heads, Wilson interval, ground truth. No downloads."""

import math

import numpy as np
import pytest

from evaluation.team1.missed_heads import (
    covered_fraction,
    head_inside_detection,
    iou_matrix,
    matched_by_detection,
    missed_head_rate,
    proxy_heads,
    wilson,
)


def test_coverage_full_none_and_half():
    head = np.array([10, 10, 20, 20])
    assert covered_fraction(head, np.array([[0, 0, 30, 30]])) == pytest.approx(1.0)
    assert covered_fraction(head, np.zeros((0, 4))) == 0.0
    assert covered_fraction(head, np.array([[50, 50, 60, 60]])) == 0.0
    assert covered_fraction(head, np.array([[10, 10, 15, 20]])) == pytest.approx(0.5)


def test_overlapping_blur_boxes_are_not_counted_twice():
    head = np.array([0, 0, 10, 10])
    two = np.array([[0, 0, 6, 10], [4, 0, 10, 10]])  # overlap in x 4-6: union is the whole head
    assert covered_fraction(head, two) == pytest.approx(1.0)
    l_shape = np.array([[0, 0, 10, 5], [0, 0, 5, 10]])  # 50 + 50 - 25 = 75 of 100
    assert covered_fraction(head, l_shape) == pytest.approx(0.75)


def test_proxy_head_is_top_of_person_box():
    p = proxy_heads(np.array([[100, 200, 140, 300]]), 0.15)
    assert p.tolist() == [[100, 200, 140, 215]]


def test_wilson_interval():
    lo, hi = wilson(0, 30)
    assert lo == 0.0 and 0.10 < hi < 0.12  # 0 misses in 30 is still compatible with ~11%
    lo, hi = wilson(5, 50)
    assert lo < 0.10 < hi
    assert all(math.isnan(v) for v in wilson(0, 0))


def test_missed_head_rate_counts_and_size_buckets():
    gt = [np.array([[0, 0, 10, 10], [100, 100, 150, 150]]), np.array([[0, 0, 30, 30]])]
    blur = [np.array([[0, 0, 10, 10]]), np.zeros((0, 4))]  # image 1: 1 of 2 blurred; image 2: none
    r = missed_head_rate(gt, blur, min_coverage=0.8, size_edges_px=[20, 40])
    assert (r["heads"], r["missed"]) == (3, 2) and r["rate"] == pytest.approx(2 / 3)
    b = r["by_head_height_px"]
    assert b["0-20"]["missed"] == 0 and b["20-40"]["missed"] == 1 and b["40-inf"]["missed"] == 1
    empty = missed_head_rate(gt, blur, 0.8, size_edges_px=[5])["by_head_height_px"]["0-5"]
    assert empty == {"heads": 0, "missed": 0, "rate": None, "ci95": None}


def test_needs_one_blur_list_per_image():
    with pytest.raises(ValueError):
        missed_head_rate([np.zeros((1, 4))], [], 0.8)


def test_ground_truth_prefers_labeled_heads_then_proxy():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from perception.privacy.eval_missed_heads import load_ground_truth

    cfg = {"head_category": "head", "person_category": "person", "proxy_top_fraction": 0.15}
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg"}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "head"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [100, 200, 40, 100]},
            {"image_id": 1, "category_id": 2, "bbox": [110, 200, 20, 20]},
        ],
    }
    source, gt, persons = load_ground_truth(coco, cfg)
    assert source == "labeled_heads" and gt[1].tolist() == [[110, 200, 130, 220]]
    coco["annotations"] = coco["annotations"][:1]  # no head labels -> proxy from the person box
    source, gt, persons = load_ground_truth(coco, cfg)
    assert source == "person_proxy" and gt[1].tolist() == [[100, 200, 140, 215]]
    # an "ignore" region (crowd box) is not a person: it must not become a proxy head
    coco["annotations"].append(
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 300, 90], "iscrowd": 1}
    )
    source, gt, persons = load_ground_truth(coco, cfg)
    assert gt[1].tolist() == [[100, 200, 140, 215]]


def test_iou_and_one_to_one_matching():
    gt = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [0, 0, 10, 10]])
    det = np.array([[1, 1, 11, 11], [200, 200, 210, 210]])
    assert iou_matrix(gt[:1], det[:1])[0, 0] == pytest.approx(81 / 119)
    # one detection can only find one of the two identical labeled people
    assert matched_by_detection(gt, det, 0.5).tolist() == [True, False, False]
    assert matched_by_detection(gt, np.zeros((0, 4)), 0.5).tolist() == [False, False, False]


def test_head_inside_detection():
    heads = np.array([[10, 10, 20, 20], [300, 300, 310, 310]])
    assert head_inside_detection(heads, np.array([[0, 0, 50, 100]])).tolist() == [True, False]


def test_misses_split_by_detection():
    gt = [np.array([[0, 0, 10, 10], [50, 50, 60, 60], [90, 90, 99, 99]])]
    blur = [np.array([[0, 0, 10, 10]])]  # only the first head is blurred
    found = [np.array([True, True, False])]  # the third person was never detected
    r = missed_head_rate(gt, blur, 0.8, [10], detected=found)["by_detection"]
    assert (r["person_detected"]["heads"], r["person_detected"]["missed"]) == (2, 1)
    assert (r["person_not_detected"]["heads"], r["person_not_detected"]["missed"]) == (1, 1)
    with pytest.raises(ValueError):
        missed_head_rate(gt, blur, 0.8, detected=[np.array([True])])
