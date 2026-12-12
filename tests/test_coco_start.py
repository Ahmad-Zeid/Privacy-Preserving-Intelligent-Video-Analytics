"""coco_start: each class's class-layer row starts from its own COCO row, in RF-DETR's label order.

RF-DETR reads a Roboflow COCO folder with `remap_category_ids=True`: categories sorted by id become
labels 0..N-1, and label k is trained on class-layer row k (N + 1 rows; the last is spare). COCO's
pretrained layer is indexed by COCO category id (person = 1). Bug found Dec 2026: rows were
written by category id (row 0 empty), so every class started from the previous class's COCO row.
"""

import json

import pytest

from perception.detector.coco_start import coco_rows

COCO = {1: "person", 2: "bicycle", 27: "backpack", 31: "handbag", 33: "suitcase"}
OURS = [  # the active-learning classes, as merge_classes numbers them
    {"id": 1, "name": "person"},
    {"id": 2, "name": "backpack"},
    {"id": 3, "name": "handbag"},
    {"id": 4, "name": "suitcase"},
]


def test_label_k_gets_the_coco_row_of_the_kth_class_and_the_last_row_is_spare():
    assert coco_rows(OURS, {}, COCO) == [1, 27, 31, 33, 0]


def test_the_order_follows_the_category_ids_not_the_list_order():
    shuffled = [OURS[2], OURS[0], OURS[3], OURS[1]]
    assert coco_rows(shuffled, {}, COCO) == [1, 27, 31, 33, 0]


def test_person_never_starts_from_an_empty_row():
    assert coco_rows(OURS, {}, COCO)[0] == 1  # the bug gave label 0 (person) COCO's empty row 0


def test_rows_match_the_labels_rfdetr_itself_derives(tmp_path):
    """Uses RF-DETR's own category -> label mapping when RF-DETR is installed (Colab, CI)."""
    coco_mod = pytest.importorskip("rfdetr.datasets.coco")
    derive = getattr(coco_mod, "_train_split_cat2label", None)
    if derive is None:
        pytest.skip("this RF-DETR version has no _train_split_cat2label")
    (tmp_path / "train").mkdir()
    ann = {"images": [], "categories": [c | {"supercategory": ""} for c in OURS]}
    ann["annotations"] = [{"id": c["id"], "image_id": 1, "category_id": c["id"]} for c in OURS]
    (tmp_path / "train/_annotations.coco.json").write_text(json.dumps(ann))
    cat2label = derive(tmp_path)
    rows = coco_rows(OURS, {}, COCO)
    by_name = {name: i for i, name in COCO.items()}
    for c in OURS:
        assert rows[cat2label[c["id"]]] == by_name[c["name"]], c["name"]
