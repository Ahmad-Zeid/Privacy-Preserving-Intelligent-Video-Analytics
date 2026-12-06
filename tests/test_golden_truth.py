"""CVAT exports -> golden ground truth: ignore boxes become crowd regions (no downloads)."""

import hashlib
import json

import pytest

from perception.labeling import golden_truth as gt

CLASSES = ["person", "backpack", "handbag", "suitcase"]


def cvat_export(images, annotations):
    """A CVAT-style COCO 1.0 export; CVAT numbers its labels its own way (ignore first here)."""
    names = ["ignore", "suitcase", "person", "handbag", "backpack"]
    cats = [{"id": i + 1, "name": n, "supercategory": ""} for i, n in enumerate(names)]
    imgs = [
        {"id": i + 1, "file_name": f, "width": 1280, "height": 715} for i, f in enumerate(images)
    ]
    anns = []
    for n, (image, name, bbox) in enumerate(annotations, 1):
        ann = {"id": n, "image_id": image, "category_id": names.index(name) + 1, "bbox": bbox}
        anns.append(ann | {"area": bbox[2] * bbox[3], "iscrowd": 0, "segmentation": []})
        anns[-1]["attributes"] = {"occluded": False}
    return {"categories": cats, "images": imgs, "annotations": anns}


def test_ignore_box_becomes_a_crowd_region_for_every_class():
    scratch = cvat_export(["001_a.jpg"], [(1, "person", [10, 20, 30, 80])])
    drafts = cvat_export(
        ["011_b.jpg", "012_c.jpg"],
        [(1, "handbag", [5, 5, 10, 10]), (2, "ignore", [100, 100, 50, 20])],
    )
    out = gt.to_ground_truth([scratch, drafts], CLASSES)

    assert [c["name"] for c in out["categories"]] == CLASSES  # no `ignore` class
    assert [(i["id"], i["file_name"]) for i in out["images"]] == [
        (1, "001_a.jpg"),
        (2, "011_b.jpg"),
        (3, "012_c.jpg"),
    ]
    anns = out["annotations"]
    assert [a["id"] for a in anns] == list(range(1, 7))
    person, handbag, *crowd = anns
    assert (person["image_id"], person["category_id"], person["iscrowd"]) == (1, 1, 0)
    assert (handbag["image_id"], handbag["category_id"], handbag["area"]) == (2, 3, 100)
    assert sorted(a["category_id"] for a in crowd) == [1, 2, 3, 4]
    assert all(a["iscrowd"] == 1 and a["image_id"] == 3 for a in crowd)
    assert all(a["bbox"] == [100, 100, 50, 20] and a["area"] == 1000 for a in crowd)
    assert out["info"]["ignore_regions"] == 1


@pytest.mark.parametrize(
    ("exports", "error"),
    [
        ([cvat_export(["001_a.jpg"], [])] * 2, "two exports"),
        ([cvat_export(["practice_1_v.jpg"], [])], "practice frame"),
        ([cvat_export(["001_a.jpg"], [(1, "person", [0, 0, 0, 5])])], "empty box"),
    ],
)
def test_bad_exports_are_refused(exports, error):
    with pytest.raises(ValueError, match=error):
        gt.to_ground_truth(exports, CLASSES)


def test_unknown_label_is_refused():
    export = cvat_export(["001_a.jpg"], [])
    export["categories"].append({"id": 9, "name": "car"})
    with pytest.raises(ValueError, match="car"):
        gt.to_ground_truth([export], CLASSES)


def test_build_writes_the_layout_evaluation_reads(tmp_path, capsys):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "001_a.jpg").write_text("picture")
    export = tmp_path / "scratch.json"
    boxes = [
        (1, "ignore", [0, 0, 9, 9]),
        (1, "person", [20, 20, 9, 30]),
        (1, "person", [40, 20, 9, 30]),
    ]
    export.write_text(
        json.dumps(cvat_export(["001_a.jpg"], boxes + [(1, "suitcase", [5, 5, 9, 9])]))
    )
    out = gt.build([export], frames, tmp_path / "golden/test")
    assert (out / "001_a.jpg").read_text() == "picture"
    coco = json.loads((out / "_annotations.coco.json").read_text())
    assert len(coco["annotations"]) == 3 + 4  # 3 boxes + 1 ignore box as 4 crowd regions
    printed = capsys.readouterr().out
    assert "1 frames | person 2, backpack 0, handbag 0, suitcase 1 | ignore 1" in printed
    sha = hashlib.sha256((out / "_annotations.coco.json").read_bytes()).hexdigest()
    assert f"sha256 of _annotations.coco.json: {sha}" in printed

    (frames / "001_a.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="001_a.jpg"):
        gt.build([export], frames, tmp_path / "other")


def test_coco_scoring_ignores_detections_in_an_ignore_region():
    pytest.importorskip("pycocotools")  # not installed in CI
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    export = cvat_export(
        ["001_a.jpg"], [(1, "person", [0, 0, 20, 40]), (1, "ignore", [600, 300, 200, 100])]
    )
    coco = COCO()
    coco.dataset = gt.to_ground_truth([export], CLASSES)
    coco.createIndex()
    dets = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 40], "score": 0.8},
        {"image_id": 1, "category_id": 1, "bbox": [650, 320, 20, 40], "score": 0.9},  # in region
    ]
    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.params.catIds = [1]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    assert ev.stats[0] == pytest.approx(1.0)  # the detection in the region is no false alarm
