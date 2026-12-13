"""Golden tracking ground truth (B): CVAT for video exports -> MOTChallenge files, on tiny XMLs."""

import configparser
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from perception.labeling import golden_tracking_truth as gtt

ROOT = Path(__file__).resolve().parents[1]
BAGS = ["backpack", "handbag", "suitcase"]


def box(frame, x0, outside=0, w=10):
    return (
        f'<box frame="{frame}" keyframe="1" outside="{outside}" occluded="0" '
        f'xtl="{x0}" ytl="5.5" xbr="{x0 + w}" ybr="25.5" z_order="0"></box>'
    )


def cvat(*tracks):
    """A CVAT for video 1.1 export; each track is (id, label, [box xml, ...])."""
    body = "".join(
        f'<track id="{i}" label="{label}" source="manual">{"".join(boxes)}</track>'
        for i, label, boxes in tracks
    )
    head = '<?xml version="1.0" encoding="utf-8"?><annotations><version>1.1</version>'
    return f"{head}{body}</annotations>"


def test_outside_boxes_are_dropped_and_reentry_stays_one_track(tmp_path):
    xml = tmp_path / "w.xml"
    # Person: frames 0-1, gone at 2 (outside), back at 3 (same track: re-entry), gone at 4.
    xml.write_text(
        cvat((0, "person", [box(0, 1), box(1, 2), box(2, 2, 1), box(3, 9), box(4, 9, 1)]))
    )
    (track,) = gtt.read_cvat(xml, n_frames=5)
    assert track["label"] == "person" and sorted(track["boxes"]) == [0, 1, 3]
    assert track["boxes"][3] == [9.0, 5.5, 19.0, 25.5]
    with pytest.raises(ValueError, match="outside the window"):
        gtt.read_cvat(xml, n_frames=4)
    xml.write_text('<annotations><image id="0" name="a.jpg"></image></annotations>')
    with pytest.raises(ValueError, match="CVAT for images"):
        gtt.read_cvat(xml, n_frames=5)


def test_rows_number_frames_from_1_and_ids_by_first_appearance():
    tracks = [
        {"label": "person", "boxes": {2: [10.0, 20, 30, 60], 3: [11.0, 20, 31, 60]}},
        {"label": "person", "boxes": {0: [0.0, 0, 5, 10], 4: [1.0, 0, 6, 10]}},  # re-enters at 4
        {"label": "backpack", "boxes": {1: [40.0, 40, 50, 50]}},
    ]
    rows = gtt.gt_rows(tracks, ["person"])
    assert [(r[0], r[1]) for r in rows] == [(1, 1), (3, 2), (4, 2), (5, 1)]
    assert rows[1] == (3, 2, 10.0, 20, 20.0, 40, 1, 1, 1)  # 0-based x y, then w h; flag 1, class 1
    assert gtt.mot_text(rows[:1]) == "1,1,0.00,0.00,5.00,10.00,1,1,1\n"
    with pytest.raises(ValueError, match="empty box"):
        gtt.gt_rows([{"label": "person", "boxes": {0: [5.0, 0, 5, 10]}}], ["person"])


def test_bags_are_one_class_and_ignore_boxes_go_into_both_sets():
    tracks = [
        {"label": "suitcase", "boxes": {0: [0.0, 0, 10, 10]}},
        {"label": "ignore", "boxes": {0: [100.0, 0, 140, 30], 1: [101.0, 0, 141, 30]}},
        {"label": "person", "boxes": {1: [50.0, 0, 60, 40]}},
        {"label": "backpack", "boxes": {1: [20.0, 0, 30, 10]}},
    ]
    bags = gtt.gt_rows(tracks, BAGS)
    assert [r[:2] + r[6:8] for r in bags] == [
        (1, 1, 1, 1),  # suitcase -> class 1
        (1, 3, 0, 8),  # ignore: flag 0, class 8, ID after the 2 bags
        (2, 2, 1, 1),  # backpack -> class 1
        (2, 3, 0, 8),
    ]
    people = gtt.gt_rows(tracks, ["person"])
    assert [r[:2] + r[6:8] for r in people] == [(1, 2, 0, 8), (2, 1, 1, 1), (2, 2, 0, 8)]


def test_drop_ignored_follows_caltech_intersection_over_the_tracker_box():
    gt = [
        (1, 1, 100, 100, 40, 30, 0, 8, 1),  # ignore box over a distant pair
        (1, 2, 300, 100, 20, 60, 1, 1, 1),  # a person: never drops anything
        (2, 2, 300, 100, 20, 60, 1, 1, 1),
    ]
    tracker = [
        (1, 7, 102, 102, 15, 25, 1, -1, -1, -1),  # inside the ignore box
        (1, 8, 120, 102, 15, 25, 1, -1, -1, -1),  # also inside: both are dropped
        (1, 9, 130, 110, 30, 20, 1, -1, -1, -1),  # 1/3 inside: kept
        (1, 4, 300, 100, 20, 60, 1, -1, -1, -1),  # on the person: kept
        (2, 7, 102, 102, 15, 25, 1, -1, -1, -1),  # frame 2 has no ignore box: kept
    ]
    assert [(r[0], r[1]) for r in gtt.drop_ignored(tracker, gt)] == [(1, 9), (1, 4), (2, 7)]
    assert gtt.drop_ignored(tracker, gt[1:]) == tracker  # no ignore boxes: unchanged


def make_windows(tmp_path):
    """Two windows of 3 frames with their frames and SAM 3 records, a config, and the exports."""
    windows = tmp_path / "windows.csv"
    windows.write_text(
        "clip,site,start_s,end_s,sample_fps,replaced\n"
        "2018-03-07.10-55-00.11-00-00.bus.A,bus,10,11,3,\n"
        "2018-03-07.10-55-00.11-00-00.school.B,school,20,21,3,\n"
    )
    cfg = yaml.safe_load((ROOT / "configs/labeling/golden_B_prelabels.yaml").read_text())
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg | {"windows": str(windows)}))
    a, b = "1_2018-03-07.10-55-00.11-00-00.bus.A", "2_2018-03-07.10-55-00.11-00-00.school.B"
    frames, exports = tmp_path / "drive/frames", tmp_path / "drive/cvat"
    for name in (a, b):
        (frames / name).mkdir(parents=True)
        for k in range(3):
            (frames / name / f"{name}_{k:03d}.jpg").write_bytes(f"jpeg {name} {k}".encode())
            meta = {"width": 1280, "height": 720}
            (frames / name / f"{name}_{k:03d}.json").write_text(json.dumps(meta))
    exports.mkdir()
    (exports / f"{a}.xml").write_text(
        cvat(
            (4, "person", [box(1, 50), box(2, 52)]),
            (0, "person", [box(0, 10), box(1, 10, 1), box(2, 12)]),  # leaves at 1, back at 2
            (2, "handbag", [box(0, 80)]),
            (3, "ignore", [box(0, 200, w=40), box(1, 200, w=40), box(2, 200, w=40)]),
        )
    )
    (exports / f"{b}.xml").write_text(cvat((0, "suitcase", [box(0, 5), box(1, 5), box(2, 5)])))
    return config, frames, exports, a, b


def test_build_writes_both_sets_for_trackeval(tmp_path, capsys):
    config, frames, exports, a, b = make_windows(tmp_path)
    out = tmp_path / "drive/ground_truth"
    counts = gtt.build(exports, frames, out, config=config)
    assert counts[a] == {
        "person_tracks": 2, "person_boxes": 4, "bag_tracks": 1, "bag_boxes": 1,
        "ignore_tracks": 1, "ignore_boxes": 3,
    }  # fmt: skip
    assert counts[b]["bag_boxes"] == 3 and counts[b]["person_tracks"] == 0

    people = (out / f"GoldenB_person-test/{a}/gt/gt.txt").read_text().splitlines()
    assert people == [
        "1,1,10.00,5.50,10.00,20.00,1,1,1",  # first to appear -> ID 1 (CVAT track 0)
        "1,3,200.00,5.50,40.00,20.00,0,8,1",  # ignore after the 2 people
        "2,2,50.00,5.50,10.00,20.00,1,1,1",
        "2,3,200.00,5.50,40.00,20.00,0,8,1",
        "3,1,12.00,5.50,10.00,20.00,1,1,1",  # back after leaving: same ID
        "3,2,52.00,5.50,10.00,20.00,1,1,1",
        "3,3,200.00,5.50,40.00,20.00,0,8,1",
    ]
    bags = (out / f"GoldenB_bag-test/{a}/gt/gt.txt").read_text().splitlines()
    assert bags[0] == "1,1,80.00,5.50,10.00,20.00,1,1,1" and bags[1].endswith(",0,8,1")
    assert len((out / f"GoldenB_bag-test/{b}/gt/gt.txt").read_text().splitlines()) == 3

    ini = configparser.ConfigParser()
    ini.read(out / f"GoldenB_bag-test/{b}/seqinfo.ini")
    assert dict(ini["Sequence"]) == {
        "name": b, "imdir": "img1", "framerate": "3", "seqlength": "3",
        "imwidth": "1280", "imheight": "720", "imext": ".jpg",
    }  # fmt: skip
    for s in ("person", "bag"):
        assert (out / f"seqmaps/GoldenB_{s}-test.txt").read_text() == f"name\n{a}\n{b}\n"
        img1 = out / f"GoldenB_{s}-test/{a}/img1"
        assert sorted(p.name for p in img1.iterdir()) == ["000001.jpg", "000002.jpg", "000003.jpg"]
        assert (img1 / "000003.jpg").read_bytes() == f"jpeg {a} 2".encode()

    printed = capsys.readouterr().out
    digest = hashlib.sha256((out / f"GoldenB_person-test/{a}/gt/gt.txt").read_bytes()).hexdigest()
    assert f"sha256 {digest}  GoldenB_person-test/{a}/gt/gt.txt" in printed
    assert (
        printed.count("sha256 ") == 2 * 2 * 2 + 2 + 1
    )  # gt + ini per window and set, seqmaps, frames
    assert (exports / f"{a}.xml").read_text().startswith("<?xml")  # the labels are only read


def test_build_refuses_missing_exports_and_unknown_labels(tmp_path):
    config, frames, exports, a, b = make_windows(tmp_path)
    out = tmp_path / "drive/ground_truth"
    (exports / f"{b}.xml").write_text(cvat((0, "bicycle", [box(0, 5)])))
    with pytest.raises(ValueError, match="bicycle"):
        gtt.build(exports, frames, out, config=config)
    (exports / f"{b}.xml").unlink()
    with pytest.raises(FileNotFoundError, match=b):
        gtt.build(exports, frames, out, config=config)
    with pytest.raises(ValueError, match="inside the repo"):
        gtt.build(exports, frames, ROOT / "ground_truth", config=config)
