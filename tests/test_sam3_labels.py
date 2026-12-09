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
    clips = {s: (ROOT / f).read_text().split() for s, f in cfg["clips"].items()}
    sl.check_clips(clips)
    assert len(clips["train"]) > len(clips["valid"]) > 0
    # Split by date and start hour: cameras filming the same moment must stay on the same side.
    hours = {s: {c[:13] for c in ids} for s, ids in clips.items()}
    assert not hours["train"] & hours["valid"]
    pipeline = yaml.safe_load((ROOT / "configs/perception.yaml").read_text())
    assert set(pipeline["detector"]["classes"]) <= set(cfg["classes"])
    for f in (ROOT / "configs/detector").glob("*_pseudolabel.yaml"):
        assert yaml.safe_load(f.read_text())["dataset"] == cfg["output"]


def test_clip_url_uses_the_hour_the_clip_ends():
    url = sl.clip_url("2018-03-15.14-55-00.15-00-00.bus.G331")
    assert url.endswith("/2018-03-15/15/2018-03-15.14-55-00.15-00-00.bus.G331.r13.avi")


def test_held_out_clips_are_refused(tmp_path):
    golden = tmp_path / "golden.txt"
    golden.write_text("a\nb\n")
    with pytest.raises(ValueError, match="test clips"):
        sl.check_clips({"train": ["b"], "valid": ["c"]}, [golden, tmp_path / "missing.txt"])


def test_same_bag_found_twice_keeps_the_surer_box():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [0, 0, 30, 90]], dtype=float)
    assert sl.drop_duplicates(boxes, np.array([0.6, 0.9, 0.8]), 0.7) == [1, 2]
    assert sl.drop_duplicates(np.zeros((0, 4)), np.zeros(0), 0.7) == []


def test_prefetch_keeps_order():
    items = [str(i) for i in range(7)]
    assert list(sl.prefetch(items, int, ahead=3)) == [(i, int(i)) for i in items]


def test_label_writes_dataset_and_continues_on_a_new_machine(tmp_path, monkeypatch):
    for split, ids in {"train": "a b", "valid": "c"}.items():
        (tmp_path / f"{split}.txt").write_text(ids)
    files = {s: str(tmp_path / f"{s}.txt") for s in ("valid", "train")}
    cfg = yaml.safe_load(CONFIG.read_text()) | {"clips": files}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(cfg))
    calls = []

    def fake_label_clip(clip, frames, labeler, split_dir, max_width):
        calls.append(clip)
        (split_dir / clip).mkdir(parents=True)
        (split_dir / clip / "0.jpg").write_text("picture")
        size = {"file_name": f"{clip}/0.jpg", "width": 100, "height": 50}
        return [size | {"boxes": [[10, 10, 30, 40]], "scores": [0.9], "labels": [1]}]

    monkeypatch.setattr(sl, "download_frames", lambda clip, every: [])
    monkeypatch.setattr(sl, "label_clip", fake_label_clip)
    run = {"config": config, "backup": tmp_path / "drive", "labeler": object()}

    sl.label(data_root=tmp_path / "pc1", max_clips=1, splits=("train",), **run)
    assert len(calls) == 1
    assert not (tmp_path / "pc1" / cfg["output"] / "valid/_annotations.coco.json").exists()
    sl.label(data_root=tmp_path / "pc1", max_clips=1, **run)  # trial
    assert len(calls) == 2
    sl.label(data_root=tmp_path / "pc1", **run)
    assert sorted(calls) == ["a", "b", "c"]
    out = sl.label(data_root=tmp_path / "pc2", **run)  # new machine: everything from the backup
    assert len(calls) == 3
    assert (out / "train/a/0.jpg").read_text() == "picture"

    coco = json.loads((out / "train/_annotations.coco.json").read_text())
    assert sorted(i["file_name"] for i in coco["images"]) == ["a/0.jpg", "b/0.jpg"]
    assert coco["annotations"][1]["image_id"] == 2
    assert coco["annotations"][0]["bbox"] == [10, 10, 20, 30]
    assert coco["categories"][coco["annotations"][0]["category_id"] - 1]["name"] == "backpack"

    config.write_text(yaml.safe_dump(cfg | {"score_threshold": 0.8}))
    with pytest.raises(ValueError, match="other settings"):
        sl.label(data_root=tmp_path / "pc1", **run)


def test_every_gpu_labels_a_part_and_the_parts_are_put_together(tmp_path, monkeypatch):
    for split, ids in {"train": "a b c", "valid": "d"}.items():
        (tmp_path / f"{split}.txt").write_text(ids)
    files = {s: str(tmp_path / f"{s}.txt") for s in ("valid", "train")}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(yaml.safe_load(CONFIG.read_text()) | {"clips": files}))
    labeled, used = [], []

    def fake_label_clip(clip, frames, labeler, split_dir, max_width):
        labeled.append(clip)
        (split_dir / clip).mkdir(parents=True)
        return [{"file_name": f"{clip}/0.jpg", "width": 9, "height": 9} | {"boxes": []} | EMPTY]

    def fake_process(cmd, env, cwd, check):
        used.append(env["CUDA_VISIBLE_DEVICES"])
        a = cmd[cmd.index("--shard") + 1 :]
        sl.label(config, tmp_path / "data", labeler=object(), shard=(int(a[0]), int(a[1])))

    EMPTY = {"scores": [], "labels": []}
    monkeypatch.setattr(sl, "download_frames", lambda clip, every: [])
    monkeypatch.setattr(sl, "label_clip", fake_label_clip)
    monkeypatch.setattr(sl.subprocess, "run", fake_process)
    out = sl.label_on_all_gpus(config, tmp_path / "data", gpus=["0", "1"])
    assert sorted(labeled) == ["a", "b", "c", "d"] and sorted(used) == ["0", "1"]
    train = json.loads((out / "train/_annotations.coco.json").read_text())
    assert sorted(i["file_name"] for i in train["images"]) == ["a/0.jpg", "b/0.jpg", "c/0.jpg"]
