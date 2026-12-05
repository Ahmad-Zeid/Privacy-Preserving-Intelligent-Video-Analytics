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
CONFIG = ROOT / "configs/labeling/golden_A_prelabels.yaml"
P1_SAM3 = ROOT / "configs/labeling/sam3_pseudo_v1.yaml"
CLASSES = ["person", "backpack", "handbag", "suitcase"]


def test_config_states_golden_a_settings_and_the_golden_frames():
    s = gp.load_settings(CONFIG)
    # Golden A was made with these 4 classes (run.json on Drive), whatever P1's config says now.
    assert s["sam3"]["classes"] == CLASSES and s["sam3"]["max_width"] == 1280
    # The rest must still match P1's SAM 3 settings, so drift on either side gets noticed.
    p1 = yaml.safe_load(P1_SAM3.read_text())
    assert {k: s["sam3"][k] for k in gp.SAM3_KEYS if k != "classes"} == {
        k: p1[k] for k in gp.SAM3_KEYS if k != "classes"
    }
    rows = gp.read_rows(ROOT / s["frames"])
    assert len(rows) == 100 and 0 < s["scratch_frames"] < len(rows)
    assert gp.file_name(rows[0]) == f"001_{rows[0]['clip']}.jpg"
    practice = gp.practice_rows(s["practice"], rows)
    assert len(practice) == 5 and practice[1]["frame"] == 90 * 30
    assert gp.file_name(practice[0]) == f"practice_1_{s['practice']['clip']}.jpg"
    assert {gp.task(r, 10) for r in practice} == {"practice"}


def test_config_must_state_its_sam3_settings(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    bad = tmp_path / "c.yaml"
    for sam3 in ("configs/labeling/sam3_pseudo_v1.yaml", {"model": "facebook/sam3"}):
        bad.write_text(yaml.safe_dump(cfg | {"sam3": sam3}))
        with pytest.raises(ValueError, match="exactly"):
            gp.load_settings(bad)


def test_practice_clip_must_be_a_validation_clip(tmp_path):
    v1, v2, g1 = (f"2018-03-05.13-15-00.13-20-00.school.G{n}" for n in (1, 2, 3))
    golden = [{"clip": g1}]
    valid = tmp_path / "valid.txt"
    valid.write_text(f"{v1}\n{g1}\n")
    practice = {"clip": v2, "split": str(valid), "times_s": [30], "fps": 30}
    with pytest.raises(ValueError, match="not in"):
        gp.practice_rows(practice, golden)
    with pytest.raises(ValueError, match="test clip"):
        gp.practice_rows(practice | {"clip": g1}, golden)
    row = gp.practice_rows(practice | {"clip": v1}, golden)[0]
    assert (row["frame"], row["site"]) == (900, "school")


def test_the_video_is_deleted_as_soon_as_its_frame_is_taken(tmp_path, monkeypatch):
    videos = []

    def fake_download(url, path):
        Path(path).write_bytes(b"x" * 1000)
        videos.append(Path(path))

    def fake_grab(video, frame, time_s):
        assert video.exists()
        if frame < 0:
            raise ValueError("broken video")
        return np.zeros((2, 2, 3), np.uint8)

    monkeypatch.setattr(gp.urllib.request, "urlretrieve", fake_download)
    monkeypatch.setattr(gp, "grab_frame", fake_grab)
    row = {"clip": "2018-03-15.14-55-00.15-00-00.bus.G331", "time_s": 20}
    assert gp.fetch_frame(row | {"frame": 600}).shape == (2, 2, 3)
    with pytest.raises(ValueError, match="broken"):
        gp.fetch_frame(row | {"frame": -1})
    assert len(videos) == 2 and not any(v.exists() for v in videos)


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
    valid = tmp_path / "valid.txt"
    valid.write_text("2018-03-05.13-15-00.13-20-00.school.P1\n")
    practice = {"clip": "2018-03-05.13-15-00.13-20-00.school.P1", "split": str(valid)}
    practice |= {"times_s": [30, 90], "fps": 30}
    cfg = yaml.safe_load(CONFIG.read_text()) | {"frames": str(frames), "scratch_frames": scratch}
    cfg["practice"] = practice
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
    p = "practice_{}_2018-03-05.13-15-00.13-20-00.school.P1.jpg"
    assert trial == out / "trial"
    assert labeled == [p.format(1), "001_clip1.jpg", "003_clip3.jpg"]
    assert gp.prelabel(config, out, labeler=object()) == out
    assert len(labeled) == 6 and len(set(labeled)) == 6  # nothing labeled twice

    with zipfile.ZipFile(out / "images_practice.zip") as z:
        assert z.namelist() == [p.format(1), p.format(2)]
    practice = json.loads((out / "prelabels_practice_coco.json").read_text())
    assert [i["file_name"] for i in practice["images"]] == [p.format(1), p.format(2)]
    assert not (out / "prelabels_scratch_coco.json").exists()

    with zipfile.ZipFile(out / "images_scratch.zip") as z:
        assert z.namelist() == ["001_clip1.jpg", "002_clip2.jpg"]
    with zipfile.ZipFile(out / "images.zip") as z:
        assert z.namelist() == ["003_clip3.jpg", "004_clip4.jpg"]
    coco = json.loads((out / "prelabels_coco.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == ["003_clip3.jpg", "004_clip4.jpg"]
    assert len(coco["annotations"]) == 2
    with open(out / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    tasks = ["practice"] * 2 + ["scratch"] * 2 + ["drafts"] * 2
    assert [r["cvat_task"] for r in rows] == tasks
    assert rows[4]["file_name"] == "003_clip3.jpg" and rows[4]["n_drafts"] == "1"
    run = json.loads((out / "run.json").read_text())
    assert run["git_commit"] == "abc1234"
    assert run["frames"] == {"practice": 2, "scratch": 2, "drafts": 2}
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
