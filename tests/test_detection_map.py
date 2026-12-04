"""Detection scoring helpers (no torch, no pycocotools)."""

import numpy as np

from evaluation.team1.detection_map import summarize, to_results


def test_to_results_uses_dataset_ids_and_drops_other_classes():
    boxes = [[10, 20, 30, 60], [0, 0, 5, 5]]
    res = to_results(7, boxes, [0.9, 0.8], ["backpack", "bus"], {"person": 1, "backpack": 2})
    want = {"image_id": 7, "category_id": 2, "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.9}
    assert res == [want]


def test_summarize_ignores_classes_without_labels():
    p = np.full((10, 101, 3, 4, 3), -1.0)  # IoU, recall, class, size, max dets
    p[:, :, 0, 0, -1] = 0.5
    p[0, :, 0, 0, -1] = 1.0  # IoU 0.5
    p[:, :, 1, 0, -1] = 0.1
    s = summarize(p, ["person", "backpack", "suitcase"])
    assert s["person"] == {"AP": 0.55, "AP50": 1.0, "AP_small": None}
    assert s["suitcase"]["AP"] is None
    assert s["all"]["AP"] == 0.325 and s["all"]["AP_small"] is None
