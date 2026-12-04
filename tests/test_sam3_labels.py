"""SAM 3 labeling logic, with a fake labeler (no torch, no downloads)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.labeling import sam3_labels as sl

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/labeling/sam3_pseudo_v1.yaml"


def test_config_matches_pipeline_and_detector():
    cfg = yaml.safe_load(CONFIG.read_text())
    sl.check_clips(cfg["clips"])
    pipeline = yaml.safe_load((ROOT / "configs/perception.yaml").read_text())
    assert cfg["classes"] == pipeline["detector"]["classes"]
    detector = yaml.safe_load((ROOT / "configs/detector/rfdetr_s_pseudolabel.yaml").read_text())
    assert detector["dataset"] == cfg["output"]


def test_clip_url_uses_the_hour_the_clip_ends():
    url = sl.clip_url("2018-03-15.14-55-00.15-00-00.bus.G331")
    assert url.endswith("/2018-03-15/15/2018-03-15.14-55-00.15-00-00.bus.G331.r13.avi")


def test_golden_clips_are_refused(tmp_path):
    golden = tmp_path / "golden.txt"
    golden.write_text("a\nb\n")
    with pytest.raises(ValueError, match="golden"):
        sl.check_clips({"train": ["b"], "valid": ["c"]}, golden)


def test_same_bag_found_twice_keeps_the_surer_box():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [0, 0, 30, 90]], dtype=float)
    assert sl.drop_duplicates(boxes, np.array([0.6, 0.9, 0.8]), 0.7) == [1, 2]
    assert sl.drop_duplicates(np.zeros((0, 4)), np.zeros(0), 0.7) == []


def test_label_writes_dataset_and_skips_finished_clips(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text()) | {"clips": {"train": ["a", "b"], "valid": ["c"]}}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(cfg))
    calls = []

    def fake_clip(clip, labeler, out_dir, every_seconds):
        calls.append(clip)
        size = {"file_name": f"{clip}.jpg", "width": 100, "height": 50}
        return [size | {"boxes": [[10, 10, 30, 40]], "scores": [0.9], "labels": [1]}]

    monkeypatch.setattr(sl, "label_clip", fake_clip)
    out = sl.label(config, tmp_path, labeler=object())
    coco = json.loads((out / "train/_annotations.coco.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg", "b.jpg"]
    assert coco["annotations"][1]["image_id"] == 2
    assert coco["annotations"][0]["bbox"] == [10, 10, 20, 30]
    assert coco["categories"][coco["annotations"][0]["category_id"] - 1]["name"] == "backpack"

    sl.label(config, tmp_path, labeler=object())
    assert calls == ["a", "b", "c"]

    config.write_text(yaml.safe_dump(cfg | {"score_threshold": 0.8}))
    with pytest.raises(ValueError, match="other settings"):
        sl.label(config, tmp_path, labeler=object())
