"""Active-learning pool and class mapping (no GPU, no Drive: a few toy frames)."""

import json

import pytest
import yaml

from perception.active_learning.labels import as_frames, merge_classes
from perception.active_learning.pool import build_pool, clip_of, held_out_clips, load_pool
from perception.labeling.sam3_labels import REPO

CLASSES = ["person", "backpack", "handbag", "suitcase"]
MERGE = {"briefcase": "handbag", "shopping bag": "handbag"}


def sam3_coco():
    """3 frames of 2 clips, with SAM 3's 13-class ids (a few of them)."""
    names = ["person", "backpack", "handbag", "suitcase", "briefcase", "shopping bag", "box"]
    coco = {"categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
    coco["images"] = [
        {"id": 1, "file_name": "clipA/00000.jpg", "width": 100, "height": 100},
        {"id": 2, "file_name": "clipA/00150.jpg", "width": 100, "height": 100},
        {"id": 3, "file_name": "clipB/00000.jpg", "width": 100, "height": 100},
    ]
    boxes = [(1, 1), (1, 5), (1, 7), (2, 6), (3, 2), (3, 4)]  # (image, category)
    coco["annotations"] = [
        {"id": k, "image_id": i, "category_id": c, "bbox": [k, k, 10, 20], "iscrowd": 0}
        | {"score": 0.9}
        for k, (i, c) in enumerate(boxes, 1)
    ]
    return coco


def test_briefcase_and_shopping_bag_become_handbag_and_other_classes_go():
    out = merge_classes(sam3_coco(), CLASSES, MERGE)
    assert [c["name"] for c in out["categories"]] == CLASSES
    assert [c["id"] for c in out["categories"]] == [1, 2, 3, 4]
    name = {c["id"]: c["name"] for c in out["categories"]}
    got = [(a["image_id"], name[a["category_id"]]) for a in out["annotations"]]
    # briefcase (1) and shopping bag (2) -> handbag; box dropped; backpack and suitcase kept
    assert got == [(1, "person"), (1, "handbag"), (2, "handbag"), (3, "backpack"), (3, "suitcase")]
    assert all(a["score"] == 0.9 for a in out["annotations"])  # other fields kept


def test_merge_into_a_class_that_is_not_kept_is_refused():
    with pytest.raises(ValueError, match="not in classes"):
        merge_classes(sam3_coco(), ["person"], MERGE)


def test_as_frames_gives_corner_boxes_and_names_for_every_image():
    frames = as_frames(merge_classes(sam3_coco(), CLASSES, MERGE))
    assert set(frames) == {"clipA/00000.jpg", "clipA/00150.jpg", "clipB/00000.jpg"}
    first = frames["clipA/00000.jpg"]
    assert first["labels"] == ["person", "handbag"]
    assert first["boxes"][0] == [1, 1, 11, 21]  # x, y, w, h -> x0, y0, x1, y1
    assert first["scores"] == [0.9, 0.9]


def test_clip_is_the_folder_of_the_frame():
    assert clip_of("2018-03-05.14-00-00.14-05-00.school.G421/00150.jpg").endswith("G421")
    with pytest.raises(ValueError):
        clip_of("loose_frame.jpg")


def test_pool_keeps_training_clips_and_thins_each_clip():
    names = [f"clipA/{i:05d}.jpg" for i in range(0, 600, 150)] + ["clipB/00000.jpg"]
    pool = build_pool(names, train_clips={"clipA", "clipB"}, held_out=set(), every=2)
    assert pool == ["clipA/00000.jpg", "clipA/00300.jpg", "clipB/00000.jpg"]


def test_pool_never_returns_a_frame_already_labeled():
    names = ["clipA/00000.jpg", "clipA/00150.jpg"]
    pool = build_pool(names, {"clipA"}, set(), exclude={"clipA/00000.jpg"})
    assert pool == ["clipA/00150.jpg"]


@pytest.mark.parametrize("clip", ["held", "stranger"])
def test_pool_refuses_held_out_or_unknown_clips(clip):
    with pytest.raises(ValueError, match=clip):
        build_pool(["clipA/00000.jpg", f"{clip}/00000.jpg"], {"clipA", "held"}, {"held"})


def test_held_out_clips_cover_golden_valid_and_test():
    held = held_out_clips()
    for name in ("golden_clips.txt", "detector_valid.txt", "detector_test.txt"):
        assert set((REPO / "data/splits" / name).read_text().split()) <= held
    train = set((REPO / "data/splits/detector_train.txt").read_text().split())
    assert not train & held  # the real splits don't overlap


def test_load_pool_reads_the_pseudo_labels_under_data_root(tmp_path):
    labels = tmp_path / "labels/sam3_v" / "train"
    labels.mkdir(parents=True)
    (labels / "_annotations.coco.json").write_text(json.dumps(sam3_coco()))
    (tmp_path / "train.txt").write_text("clipA\nclipB\n")
    cfg = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
    cfg |= {"pseudo_labels": "labels/sam3_v", "train_clips": str(tmp_path / "train.txt")}
    pool, teacher = load_pool(cfg, tmp_path, held_out=set(), exclude={"clipB/00000.jpg"})
    assert pool == ["clipA/00000.jpg", "clipA/00150.jpg"]
    assert teacher["clipA/00150.jpg"]["labels"] == ["handbag"]


def test_config_merges_only_into_its_own_classes():
    cfg = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
    assert set(cfg["merge"].values()) <= set(cfg["classes"])
    assert cfg["student"]["checkpoint"] is None  # plain COCO RF-DETR for the whole experiment
    golden = yaml.safe_load((REPO / cfg["golden"]).read_text())
    assert golden["rename"] == cfg["merge"]  # golden A is scored with the same mapping
