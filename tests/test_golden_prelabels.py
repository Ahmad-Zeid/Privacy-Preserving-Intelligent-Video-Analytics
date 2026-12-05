"""Golden-frame drafts for CVAT, with fake downloads and a fake SAM 3 (no torch, no downloads)."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.labeling import golden_prelabels as gp

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/labeling/golden_prelabels_v1.yaml"
CLASSES = ["person", "backpack", "handbag", "suitcase"]


def test_config_uses_p1_sam3_settings_and_the_golden_frames():
    s = gp.load_settings(CONFIG)
    p1 = yaml.safe_load((ROOT / s["sam3_config"]).read_text())
    assert s["sam3"] == {k: p1[k] for k in gp.SAM3_KEYS}
    assert s["sam3"]["classes"] == CLASSES and s["sam3"]["max_width"] == 1280
    rows = gp.read_rows(ROOT / s["frames"])
    assert len(rows) == 100 and 0 < s["scratch_frames"] < len(rows)
    assert gp.file_name(rows[0]) == f"001_{rows[0]['clip']}.jpg"


def test_label_order_with_a_gap_is_refused(tmp_path):
    f = tmp_path / "frames.csv"
    f.write_text("label_order,clip,site,time_s,frame\n1,a,bus,0,0\n3,b,bus,20,600\n")
    with pytest.raises(ValueError, match="without gaps"):
        gp.read_rows(f)


def test_frames_inside_the_repo_are_refused():
    with pytest.raises(ValueError, match="inside the repo"):
        gp.check_out_dir(ROOT / "data/labels")
    gp.check_out_dir(ROOT / "outputs/golden")  # gitignored


def test_cvat_coco_has_matching_names_and_no_scores():
    rec = {"file_name": "011_c.jpg", "width": 1280, "height": 720}
    rec |= {"boxes": [[10, 20, 30, 60]], "scores": [0.9], "labels": [2]}
    coco = gp.cvat_coco([rec], CLASSES)
    ann = coco["annotations"][0]
    assert coco["images"][0]["file_name"] == "011_c.jpg"
    assert ann["bbox"] == [10, 20, 20, 40] and "score" not in ann and ann["segmentation"] == []
    assert coco["categories"][ann["category_id"] - 1]["name"] == "handbag"


def make_config(tmp_path, n=4, scratch=2):
    frames = tmp_path / "frames.csv"
    lines = [f"{i},clip{i},bus,{20 * i},{600 * i}" for i in range(1, n + 1)]
    frames.write_text("label_order,clip,site,time_s,frame\n" + "\n".join(lines) + "\n")
    cfg = yaml.safe_load(CONFIG.read_text()) | {"frames": str(frames), "scratch_frames": scratch}
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(cfg))
    return config, cfg


def test_prelabel_writes_two_cvat_tasks_and_continues(tmp_path, monkeypatch):
    config, cfg = make_config(tmp_path)
    labeled = []

    def fake_label_frame(bgr, labeler, max_width, path):
        labeled.append(path.name)
        path.write_text("picture")
        return {"width": 1280, "height": 720, "scale": 2 / 3} | {
            "boxes": [[0, 0, 10, 10]],
            "scores": [0.8],
            "labels": [0],
        }

    monkeypatch.setattr(gp, "fetch_frame", lambda row: np.zeros((1, 1, 3), np.uint8))
    monkeypatch.setattr(gp, "label_frame", fake_label_frame)
    monkeypatch.setattr(gp, "git_commit", lambda: "abc1234")
    out = tmp_path / "drive"

    trial = gp.prelabel(config, out, labeler=object(), limit=1)
    assert trial == out / "trial" and labeled == ["001_clip1.jpg", "003_clip3.jpg"]
    assert gp.prelabel(config, out, labeler=object()) == out
    assert sorted(labeled) == ["001_clip1.jpg", "002_clip2.jpg", "003_clip3.jpg", "004_clip4.jpg"]

    with zipfile.ZipFile(out / "images_scratch.zip") as z:
        assert z.namelist() == ["001_clip1.jpg", "002_clip2.jpg"]
    with zipfile.ZipFile(out / "images.zip") as z:
        assert z.namelist() == ["003_clip3.jpg", "004_clip4.jpg"]
    coco = json.loads((out / "prelabels_coco.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == ["003_clip3.jpg", "004_clip4.jpg"]
    assert len(coco["annotations"]) == 2
    with open(out / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["cvat_task"] for r in rows] == ["scratch", "scratch", "drafts", "drafts"]
    assert rows[2]["file_name"] == "003_clip3.jpg" and rows[2]["n_drafts"] == "1"
    run = json.loads((out / "run.json").read_text())
    assert run["git_commit"] == "abc1234" and run["frames"] == {"scratch": 2, "drafts": 2}
    assert run["draft_boxes"]["person"] == 2
    assert not list(out.rglob("part_*"))

    config.write_text(yaml.safe_dump(cfg | {"frames": cfg["frames"], "scratch_frames": 3}))
    with pytest.raises(ValueError, match="other settings"):
        gp.prelabel(config, out, labeler=object())


def test_grab_frame_and_label_frame_on_a_tiny_video(tmp_path):
    cv2 = pytest.importorskip("cv2")  # not installed in CI
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (192, 108))
    for k in range(10):
        w.write(np.full((108, 192, 3), 20 * k, np.uint8))  # brightness tells the frame number
    w.release()

    assert abs(gp.grab_frame(video, 6, 0.2).mean() - 120) < 5
    with pytest.raises(ValueError, match="not at"):
        gp.grab_frame(video, 6, 1)
    with pytest.raises(ValueError, match="ends before"):
        gp.grab_frame(video, 30, 1)

    seen = []

    def fake_sam3(rgb):
        seen.append(rgb.shape)
        return {"boxes": [[30.0, 15.0, 90.0, 105.0]], "scores": [0.7], "labels": [3]}

    rec = gp.label_frame(np.zeros((108, 192, 3), np.uint8), fake_sam3, 128, tmp_path / "f.jpg")
    assert seen == [(108, 192, 3)]  # SAM 3 sees the full frame
    assert (rec["width"], rec["height"]) == (128, 72)
    assert rec["boxes"] == [[20.0, 10.0, 60.0, 70.0]]
    assert cv2.imread(str(tmp_path / "f.jpg")).shape == (72, 128, 3)
