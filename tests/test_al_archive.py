"""Reading SAM 3's per-clip archives (Ward's Drive backup) without running SAM 3."""

import json

import pytest

from perception.active_learning.archive import extract, unpack


@pytest.fixture
def backup(tmp_path, make_sam3_archive):
    folder = tmp_path / "drive/labels/sam3"
    make_sam3_archive(folder, "train", "clipA")
    make_sam3_archive(folder, "train", "clipB")
    return folder


def test_unpack_writes_labels_of_the_clips_found_and_lists_the_missing(backup, tmp_path):
    out = tmp_path / "local/labels/sam3"
    got = unpack(backup, out, "train", ["clipA", "clipB", "clipC"], images=False)
    assert got["found"] == 2 and got["missing"] == ["clipC"] and got["frames"] == 4
    coco = json.loads((out / "train/_annotations.coco.json").read_text())
    sam3_classes = json.loads((backup / "config.json").read_text())["classes"]
    assert [c["name"] for c in coco["categories"]] == sam3_classes  # unchanged, all of them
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


def test_config_hash_is_the_sha256_of_config_json(backup):
    import hashlib

    from perception.active_learning.archive import config_sha256

    want = hashlib.sha256((backup / "config.json").read_bytes()).hexdigest()
    assert config_sha256(backup) == want and len(want) == 64


def test_config_hash_says_where_config_json_is_missing(tmp_path):
    from perception.active_learning.archive import config_sha256

    with pytest.raises(FileNotFoundError, match="config.json"):
        config_sha256(tmp_path)
