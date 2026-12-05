"""Golden tracking drafts (B) for CVAT, with fake downloads, a fake SAM 3 and a fake tracker."""

import csv
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.labeling import golden_prelabels as gp
from perception.labeling import golden_tracking as gt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/labeling/golden_B_prelabels.yaml"
CLASSES = ["person", "backpack", "handbag", "suitcase"]
GROUP = {0: "person", 1: "bag", 2: "bag", 3: "bag"}
WINDOW = {"name": "1_c", "clip": "c", "start_s": 266.0, "sample_fps": 5.0, "n_frames": 50}


def test_config_uses_golden_a_sam3_settings_and_six_windows_of_50_frames():
    s = gp.load_settings(CONFIG)
    assert s["sam3"] == gp.load_settings(ROOT / "configs/labeling/golden_A_prelabels.yaml")["sam3"]
    assert set(s["tracking"]["groups"]) == {"person", "bag"}
    windows = gt.read_windows(ROOT / s["windows"])
    assert len(windows) == 6 and {w["n_frames"] for w in windows} == {50}
    assert windows[0]["name"] == "1_2018-03-07.10-55-00.11-00-00.bus.G508"
    assert gt.file_name(windows[0], 7).endswith("G508_007.jpg")


def test_window_frames_are_every_sixth_frame_of_a_30_fps_video():
    frames = gt.window_frames(WINDOW, 30.0)
    assert frames[:3] == [7980, 7986, 7992] and len(frames) == 50
    assert frames[-1] == 7980 + 49 * 6  # 275.8 s: the end second is not in the window
    with pytest.raises(ValueError, match="can't be sampled"):
        gt.window_frames(WINDOW, 29.97)


def rec(*labels):
    """A frame record with one box per label; box i sits at x = 10 * i."""
    boxes = [[10.0 * i, 0.0, 10.0 * i + 5, 5.0] for i in range(len(labels))]
    return {"boxes": boxes, "scores": [0.9] * len(labels), "labels": list(labels)}


def fake_step(ids_per_frame):
    frames = iter(ids_per_frame)
    return lambda r: next(frames)


def test_link_keeps_every_box_and_gives_each_track_its_most_frequent_class():
    records = [rec(0, 1), rec(0, 2), rec(0, 1), rec(0)]
    # person: ID 7 in every frame but the last; bag: ID 8, unconfirmed in frame 1
    step = fake_step([{0: 7, 1: 8}, {0: 7}, {0: 7, 1: 8}, {}])
    tracks = gt.link(records, step, GROUP, 0.1)
    assert [(t["label"], sorted(t["boxes"])) for t in tracks] == [
        (0, [0, 1, 2]),  # person 7
        (1, [0, 2]),  # bag 8: backpack twice
        (2, [1]),  # the unconfirmed handbag box keeps a track of its own
        (0, [3]),  # the last person box too
    ]
    assert sum(len(t["boxes"]) for t in tracks) == 7  # = all SAM 3 boxes
    assert tracks[1]["boxes"][2] == [10.0, 0.0, 15.0, 5.0]  # SAM 3's own box

    with pytest.raises(ValueError, match="two boxes in one frame"):
        gt.link([rec(0, 0)], fake_step([{0: 1, 1: 1}]), GROUP, 0.1)


def test_link_gives_each_track_back_its_first_box():
    # ByteTrack returns a track's first box without an ID: frame 0 has no IDs at all.
    person, bag = [100.0, 0, 160, 200], [300.0, 150, 340, 200]
    shifted = [104.0, 0, 164, 200]
    records = [
        {"boxes": [person, bag, [0.0, 0, 20, 20]], "scores": [0.9] * 3, "labels": [0, 1, 0]},
        {"boxes": [shifted, bag], "scores": [0.9] * 2, "labels": [0, 1]},
    ]
    tracks = gt.link(records, fake_step([{}, {0: 1, 1: 2}]), GROUP, 0.1)
    assert [sorted(t["boxes"]) for t in tracks] == [[0, 1], [0, 1], [0]]
    assert tracks[0]["boxes"][0] == person and tracks[2]["boxes"][0] == [0.0, 0, 20, 20]
    # A box of the other group, or one that barely overlaps, is not taken.
    records[0]["labels"] = [1, 0, 0]
    tracks = gt.link(records, fake_step([{}, {0: 1, 1: 2}]), GROUP, 0.1)
    assert sorted(len(t["boxes"]) for t in tracks) == [1, 1, 1, 1, 1]


def test_cvat_xml_ends_tracks_with_outside_boxes():
    tracks = [{"label": 0, "boxes": {0: [1, 2, 3, 4], 1: [1, 2, 3, 4], 3: [5, 6, 7, 8]}}]
    tracks.append({"label": 3, "boxes": {4: [0, 0, 9, 9]}})
    root = ET.fromstring(gt.cvat_xml(tracks, CLASSES, n_frames=5))
    assert root.find("version").text == "1.1"
    person, suitcase = root.findall("track")
    assert (person.get("id"), person.get("label"), suitcase.get("label")) == (
        "0",
        "person",
        "suitcase",
    )
    got = [(b.get("frame"), b.get("outside")) for b in person.findall("box")]
    assert got == [("0", "0"), ("1", "0"), ("2", "1"), ("3", "0"), ("4", "1")]  # gap, then end
    assert [b.get("frame") for b in suitcase.findall("box")] == ["4"]  # last frame: nothing after
    assert all(b.get("keyframe") == "1" for b in root.iter("box"))
    assert person.find("box").get("xbr") == "3.00"


def make_config(tmp_path):
    windows = tmp_path / "windows.csv"
    windows.write_text(
        "clip,site,start_s,end_s,sample_fps,replaced\n"
        "2018-03-07.10-55-00.11-00-00.bus.A,bus,10,11,3,\n"
        "2018-03-07.10-55-00.11-00-00.bus.B,bus,20,21,3,\n"
    )
    cfg = yaml.safe_load(CONFIG.read_text()) | {"windows": str(windows)}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    return config, cfg


def test_prelabel_writes_one_cvat_task_per_window_and_continues(tmp_path, monkeypatch):
    config, cfg = make_config(tmp_path)
    labeled, fetched = [], []

    def fake_fetch(window, n):
        fetched.append((window["name"], n))
        return [(1000 + k, np.zeros((1, 1, 3), np.uint8)) for k in range(n)]

    def fake_label_frame(bgr, labeler, max_width, path):
        labeled.append(path.name)
        path.write_bytes(b"jpeg")
        return {"width": 1280, "height": 720, "scale": 2 / 3} | rec(0, 1)

    monkeypatch.setattr(gt, "fetch_window", fake_fetch)
    monkeypatch.setattr(gp, "label_frame", fake_label_frame)
    monkeypatch.setattr(gp, "git_commit", lambda: "abc1234")
    always = lambda w: lambda r: {0: 5}  # noqa: E731  person linked, bag never confirmed
    out = tmp_path / "drive"
    a, b = "1_2018-03-07.10-55-00.11-00-00.bus.A", "2_2018-03-07.10-55-00.11-00-00.bus.B"

    trial = gt.prelabel(config, out, labeler=object(), limit=2, make_step=always)
    assert trial == out / "trial" and fetched == [(a, 2)]
    assert labeled == [f"{a}_000.jpg", f"{a}_001.jpg"]
    assert gt.prelabel(config, out, labeler=object(), make_step=always) == out
    assert fetched[1:] == [(a, 3), (b, 3)] and len(labeled) == 6 == len(set(labeled))

    with zipfile.ZipFile(out / b / "images.zip") as z:
        assert z.namelist() == [f"{b}_000.jpg", f"{b}_001.jpg", f"{b}_002.jpg"]
    root = ET.parse(out / b / "drafts_cvat.xml").getroot()
    assert [len(t.findall("box")) for t in root.iter("track")] == [3, 2, 2, 1]  # person, 3 bags
    with open(out / "manifest.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["window"], r["cvat_frame"]) for r in rows[2:4]] == [(a, "2"), (b, "0")]
    assert rows[1]["source_frame"] == "1001" and rows[1]["time_s"] == "10.333"
    run = json.loads((out / "run.json").read_text())
    assert run["git_commit"] == "abc1234" and run["windows"][a]["frames"] == 3
    assert run["windows"][a]["draft_tracks"] == {
        "person": 1,
        "backpack": 3,
        "handbag": 0,
        "suitcase": 0,
    }
    assert run["windows"][a]["one_frame_tracks"] == 3
    assert not list(out.rglob("part_*"))

    config.write_text(yaml.safe_dump(cfg | {"download_workers": 1}))
    with pytest.raises(ValueError, match="other settings"):
        gt.prelabel(config, out, labeler=object(), make_step=always)


def test_grab_window_and_preview_on_a_tiny_video(tmp_path):
    cv2 = pytest.importorskip("cv2")  # not installed in CI
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (192, 108))
    for k in range(30):
        w.write(np.full((108, 192, 3), 8 * k, np.uint8))  # brightness tells the frame number
    w.release()

    window = {"start_s": 0.2, "sample_fps": 5.0, "n_frames": 5}
    got = gt.grab_window(video, window, 3)
    assert [f for f, _ in got] == [6, 12, 18]
    assert [round(bgr.mean() / 8) for _, bgr in got] == [6, 12, 18]
    with pytest.raises(ValueError, match="ends before"):
        gt.grab_window(video, window | {"start_s": 0.9}, 5)

    dest = tmp_path / "out"
    (dest / "w").mkdir(parents=True)
    jpg = cv2.imencode(".jpg", np.zeros((108, 192, 3), np.uint8))[1].tobytes()
    with zipfile.ZipFile(dest / "w" / "images.zip", "w") as z:
        for k in range(3):
            z.writestr(f"w_{k:03d}.jpg", jpg)
    tracks = [{"label": 0, "boxes": {0: [10, 10, 50, 90], 2: [12, 10, 52, 90]}}]
    (dest / "w" / "drafts_cvat.xml").write_text(gt.cvat_xml(tracks, CLASSES, 3))
    pictures = gt.preview(dest, every=2)
    assert len(pictures) == 2 and pictures[0].shape == (108, 192, 3)
    assert pictures[0][50, 10].any()  # the box is drawn


def test_bytetrack_keeps_ids_and_returns_sam3_boxes():
    pytest.importorskip("trackers")  # perception extra, not installed in CI
    cfg = gp.load_settings(CONFIG)
    step = gt.bytetrack_step(cfg["tracking"], 5.0, CLASSES)
    # A person walking right and a backpack standing still, 6 frames.
    records = [
        {
            "boxes": [[100.0 + 5 * k, 50, 160 + 5 * k, 250], [400, 200, 440, 260]],
            "scores": [0.9, 0.8],
            "labels": [0, 1],
        }
        for k in range(6)
    ]
    records.append({"boxes": [], "scores": [], "labels": []})  # nobody in the last frame
    tracks = gt.link(records, step, GROUP, cfg["first_box_iou"])
    assert [(t["label"], sorted(t["boxes"])) for t in tracks] == [
        (0, [0, 1, 2, 3, 4, 5]),
        (1, [0, 1, 2, 3, 4, 5]),
    ]
    person = tracks[0]
    assert all(person["boxes"][k] == records[k]["boxes"][0] for k in person["boxes"])
