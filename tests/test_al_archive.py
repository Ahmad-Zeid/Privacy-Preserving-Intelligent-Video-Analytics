"""Reading SAM 3's per-clip archives (Ward's Drive backup) without running SAM 3."""

import json
import tarfile

import pytest

from perception.active_learning.archive import extract, unpack

CLASSES = ["person", "backpack", "handbag", "suitcase", "briefcase"]


def make_archive(backup, split, clip, n_frames=2):
    """One clip as sam3_labels.save_archive writes it: <split>/<clip>/*.jpg + clips/<clip>.json."""
    work = backup.parent / "work"
    frames = []
    for i in range(n_frames):
        name = f"{clip}/{i * 150:05d}.jpg"
        (work / split / name).parent.mkdir(parents=True, exist_ok=True)
        (work / split / name).write_bytes(b"jpg " + name.encode())
        frames.append({"file_name": name, "width": 64, "height": 48})
        frames[-1] |= {"boxes": [[1, 2, 11, 22]], "scores": [0.8], "labels": [i % len(CLASSES)]}
    (work / "clips").mkdir(parents=True, exist_ok=True)
    (work / f"clips/{clip}.json").write_text(json.dumps(frames))
    backup.mkdir(parents=True, exist_ok=True)
    with tarfile.open(backup / f"{clip}.tar", "w") as tar:
        for part in (f"{split}/{clip}", f"clips/{clip}.json"):
            tar.add(work / part, arcname=part)


@pytest.fixture
def backup(tmp_path):
    folder = tmp_path / "drive/labels/sam3"
    make_archive(folder, "train", "clipA")
    make_archive(folder, "train", "clipB")
    (folder / "config.json").write_text(json.dumps({"classes": CLASSES}))
    return folder


def test_unpack_writes_labels_of_the_clips_found_and_lists_the_missing(backup, tmp_path):
    out = tmp_path / "local/labels/sam3"
    got = unpack(backup, out, "train", ["clipA", "clipB", "clipC"], images=False)
    assert got["found"] == 2 and got["missing"] == ["clipC"] and got["frames"] == 4
    coco = json.loads((out / "train/_annotations.coco.json").read_text())
    assert [c["name"] for c in coco["categories"]] == CLASSES  # SAM 3's own classes, unchanged
    want = [f"clip{c}/{f:05d}.jpg" for c in "AB" for f in (0, 150)]
    assert sorted(i["file_name"] for i in coco["images"]) == want
    assert not (out / "train/clipA").exists()  # images=False: labels only


def test_extract_copies_only_the_frames_asked_for(backup, tmp_path):
    out = tmp_path / "local/labels/sam3"
    n = extract(backup, out, "train", ["clipB/00150.jpg"])
    assert n == 1
    assert (out / "train/clipB/00150.jpg").read_bytes() == b"jpg clipB/00150.jpg"
    assert not (out / "train/clipB/00000.jpg").exists()
    assert extract(backup, out, "train", ["clipB/00150.jpg"]) == 0  # already there


def test_extract_reports_a_frame_that_is_not_in_its_archive(backup, tmp_path):
    with pytest.raises(FileNotFoundError, match="clipA/99999.jpg"):
        extract(backup, tmp_path / "out", "train", ["clipA/99999.jpg"])


def test_unpack_stops_with_a_clear_message_when_nothing_is_there(tmp_path):
    with pytest.raises(FileNotFoundError, match="no SAM 3 archives"):
        unpack(tmp_path / "empty", tmp_path / "out", "train", ["clipA"])
