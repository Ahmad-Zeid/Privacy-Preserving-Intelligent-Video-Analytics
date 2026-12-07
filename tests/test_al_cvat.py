"""CVAT export (SAM 3 drafts, 4 classes) and import of the corrections, on toy frames."""

import copy
import csv
import json
import zipfile

import pytest

from perception.active_learning.cvat import cvat_name, export_round, import_round
from perception.active_learning.select import combine, pick

CLASSES = ["person", "backpack", "handbag", "suitcase"]
FRAMES = ["clipA/00000.jpg", "clipB/00150.jpg", "clipC/00300.jpg"]


def teacher_coco():
    """SAM 3 labels already mapped to the 4 classes, for the 3 frames."""
    coco = {"categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    coco["images"] = [
        {"id": k, "file_name": f, "width": 64, "height": 48} for k, f in enumerate(FRAMES, 1)
    ]
    coco["annotations"] = [
        {"id": k, "image_id": k, "category_id": k, "bbox": [1, 2, 10, 20], "iscrowd": 0}
        | {"score": 0.7}
        for k in (1, 2, 3)
    ]
    return coco


@pytest.fixture
def exported(tmp_path):
    images = tmp_path / "pictures"
    for f in FRAMES:
        (images / f).parent.mkdir(parents=True, exist_ok=True)
        (images / f).write_bytes(f.encode())
    picks = {  # clipA is picked by both strategies
        "random": pick({FRAMES[0]: 0.9, FRAMES[1]: 0.5}, n=2),
        "least_confident": pick({FRAMES[0]: 0.9, FRAMES[2]: 0.5}, n=2),
    }
    rows = combine(picks, ["random", "least_confident"])
    out = tmp_path / "round1/cvat"
    export_round(out, 1, rows, teacher_coco(), images, CLASSES)
    return out


def test_cvat_names_are_flat():
    assert cvat_name("2018-03-05.school.G421/00150.jpg") == "2018-03-05.school.G421__00150.jpg"


def test_each_job_zip_holds_its_frames_and_a_shared_frame_only_once(exported):
    def names(job):
        with zipfile.ZipFile(exported / job / "images.zip") as z:
            return sorted(z.namelist())

    assert names("random") == ["clipA__00000.jpg", "clipB__00150.jpg"]
    assert names("least_confident") == ["clipC__00300.jpg"]


def test_drafts_have_the_4_classes_and_no_scores(exported):
    drafts = json.loads((exported / "random/prelabels_coco.json").read_text())
    assert [c["name"] for c in drafts["categories"]] == CLASSES  # no `ignore`
    assert all("score" not in a for a in drafts["annotations"])
    assert [a["bbox"] for a in drafts["annotations"]] == [[1, 2, 10, 20]] * 2


def test_manifest_lists_every_strategy_of_a_frame(exported):
    with open(exported / "manifest.csv", newline="") as f:
        rows = {r["frame"]: r for r in csv.DictReader(f)}
    assert rows[FRAMES[0]]["strategies"] == "random;least_confident"
    assert rows[FRAMES[0]]["job"] == "random"
    assert rows[FRAMES[2]]["cvat_name"] == "clipC__00300.jpg"


def corrected(exported, job):
    """What CVAT exports when the labeler keeps the drafts as they are."""
    return json.loads((exported / job / "prelabels_coco.json").read_text())


def test_import_gives_back_the_original_frame_names_and_boxes(exported):
    exports = {j: corrected(exported, j) for j in ("random", "least_confident")}
    coco = import_round(exports, exported / "manifest.csv", CLASSES)
    assert sorted(i["file_name"] for i in coco["images"]) == FRAMES
    assert [c["name"] for c in coco["categories"]] == CLASSES
    assert len(coco["annotations"]) == 3
    assert all(a["iscrowd"] == 0 for a in coco["annotations"])


def test_import_refuses_an_ignore_box(exported):
    export = corrected(exported, "random")
    export["categories"].append({"id": 5, "name": "ignore"})
    export["annotations"][0]["category_id"] = 5
    exports = {"random": export, "least_confident": corrected(exported, "least_confident")}
    with pytest.raises(ValueError, match="ignore"):
        import_round(exports, exported / "manifest.csv", CLASSES)


def test_import_refuses_a_job_with_a_missing_frame(exported):
    export = corrected(exported, "random")
    export["images"] = export["images"][:1]
    export["annotations"] = [a for a in export["annotations"] if a["image_id"] == 1]
    exports = {"random": export, "least_confident": corrected(exported, "least_confident")}
    with pytest.raises(ValueError, match="clipB__00150.jpg"):
        import_round(exports, exported / "manifest.csv", CLASSES)


def test_import_refuses_a_missing_job(exported):
    with pytest.raises(ValueError, match="least_confident"):
        import_round({"random": corrected(exported, "random")}, exported / "manifest.csv", CLASSES)


def test_import_refuses_a_frame_in_the_wrong_job(exported):
    swapped = copy.deepcopy(corrected(exported, "least_confident"))
    exports = {"random": swapped, "least_confident": corrected(exported, "random")}
    with pytest.raises(ValueError, match="job"):
        import_round(exports, exported / "manifest.csv", CLASSES)


def test_export_writes_the_timing_log_template(exported):
    with open(exported / "timing_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["job"], r["frames"], r["minutes"]) for r in rows] == [
        ("random", "2", ""),
        ("least_confident", "1", ""),
    ]
