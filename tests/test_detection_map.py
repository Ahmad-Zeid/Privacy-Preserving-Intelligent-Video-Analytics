"""Detection scoring helpers (no torch, no pycocotools)."""

import numpy as np
import yaml

from evaluation.team1.detection_map import ClassMatches, gain_range, summarize, to_results
from perception.labeling.sam3_labels import REPO

GOLDEN_RENAME = yaml.safe_load((REPO / "configs/detector/golden_A_scoring.yaml").read_text())[
    "rename"
]


def test_to_results_uses_dataset_ids_and_drops_other_classes():
    boxes = [[10, 20, 30, 60], [0, 0, 5, 5]]
    res = to_results(7, boxes, [0.9, 0.8], ["backpack", "bus"], {"person": 1, "backpack": 2})
    want = {"image_id": 7, "category_id": 2, "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.9}
    assert res == [want]


def test_to_results_can_score_a_class_as_another():
    names = ["briefcase", "shopping bag", "box"]
    res = to_results(1, [[0, 0, 1, 1]] * 3, [0.9, 0.8, 0.7], names, {"handbag": 3}, GOLDEN_RENAME)
    assert [r["category_id"] for r in res] == [3, 3]


def test_summarize_ignores_classes_without_labels():
    p = np.full((10, 101, 3, 4, 3), -1.0)  # IoU, recall, class, size, max dets
    p[:, :, 0, 0, -1] = 0.5
    p[0, :, 0, 0, -1] = 1.0  # IoU 0.5
    p[:, :, 1, 0, -1] = 0.1
    s = summarize(p, ["person", "backpack", "suitcase"])
    assert s["person"] == {"AP": 0.55, "AP50": 1.0, "AP_small": None}
    assert s["suitcase"]["AP"] is None
    assert s["all"]["AP"] == 0.325 and s["all"]["AP_small"] is None
    assert "all known" not in s
    s = summarize(p, ["person", "box", "suitcase"], known={"person", "suitcase"})
    assert s["all known"]["AP"] == 0.55 and s["all"]["AP"] == 0.325


def _matches(right):
    """20 videos with 2 labels and 2 detections each; `right` = are the detections correct?"""
    group = np.repeat(np.arange(20), 2)
    scores = np.linspace(0.9, 0.1, 40)
    return ClassMatches(scores, np.tile(right, (10, 1)), group, np.full(20, 2.0))


def test_average_precision_on_hand_computed_cases():
    ones = np.ones(20)
    assert _matches(np.ones(40, bool)).ap(ones) == 1.0
    assert _matches(np.zeros(40, bool)).ap(ones) == 0.0
    # Only the surest half is right: full precision up to recall 0.5 (51 of 101 recall points).
    assert abs(_matches(np.arange(40) < 20).ap(ones) - 51 / 101) < 1e-9


def test_gain_range_tells_real_gains_from_luck():
    good, half = _matches(np.ones(40, bool)), _matches(np.arange(40) % 2 == 0)
    real = gain_range([half], [good], n=50)
    assert real["gain"] > 0.4 and 0 < real["low"] <= real["high"]
    same = gain_range([half], [half], n=50)
    assert same == {"gain": 0.0, "low": 0.0, "high": 0.0, "videos": 20}


def test_ignored_boxes_count_as_neither_right_nor_wrong():
    # 2 labels; detections by score: right, ignored (in a crowd region), wrong, right.
    right = np.array([[True, True, False, True]])
    ignored = np.array([[False, True, False, False]])
    m = ClassMatches([0.9, 0.8, 0.7, 0.6], right, [0, 0, 0, 0], [2.0], ignored)
    # Without the ignored box: right, wrong, right -> precision 1 up to recall 0.5, then 2/3.
    assert abs(m.ap(np.ones(1)) - (51 * 1 + 50 * (2 / 3)) / 101) < 1e-9


def test_compare_gives_baseline_and_checkpoint_the_same_model_options(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    import evaluation.team1.detection_map as scoring

    calls = []

    class Model:
        def __init__(self, **options):
            calls.append(("baseline", options))

        @classmethod
        def from_checkpoint(cls, path, **options):
            calls.append((path, options))
            return object()

    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRMedium=Model))
    monkeypatch.setitem(
        sys.modules, "rfdetr.assets.coco_classes", SimpleNamespace(COCO_CLASSES={1: "person"})
    )
    ev = SimpleNamespace(
        cocoGt=SimpleNamespace(cats={1: {"name": "person"}}),
        params=SimpleNamespace(catIds=[1]),
        eval={"precision": np.full((10, 101, 1, 4, 3), 0.5)},
    )
    monkeypatch.setattr(scoring, "evaluate", lambda *args, **kwargs: ev)
    monkeypatch.setattr(scoring, "class_matches", lambda ev: [_matches(np.ones(40, bool))])
    (tmp_path / "valid").mkdir()
    (tmp_path / "valid/_annotations.coco.json").write_text(json.dumps({"categories": []}))
    result = scoring.compare(
        "medium",
        tmp_path,
        tmp_path / "scores.json",
        "trained.pth",
        model_options={"resolution": 704},
    )
    assert calls == [("baseline", {"resolution": 704}), ("trained.pth", {"resolution": 704})]
    assert result["model_options"] == {"resolution": 704}
