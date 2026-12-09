"""Reading SAM 3's per-clip archives (Ward's Drive backup) without running SAM 3."""

import json
import shutil
from pathlib import Path

import pytest

from perception.active_learning.archive import DriveError, extract, mirror, unpack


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


# --- plain tar only ---------------------------------------------------------------------------


def test_a_compressed_archive_is_refused(tmp_path, make_sam3_archive):
    import tarfile

    plain = tmp_path / "plain"
    make_sam3_archive(plain, "train", "clipA")
    folder = tmp_path / "gz"
    folder.mkdir()
    (folder / "config.json").write_bytes((plain / "config.json").read_bytes())
    with tarfile.open(folder / "clipA.tar", "w:gz") as tar:
        tar.add(plain / "clipA.tar", arcname="inside.tar")
    with pytest.raises(ValueError, match="plain"):
        unpack(folder, tmp_path / "out", "train", ["clipA"], images=False)


# --- mirror: Drive archives -> Colab's local disk ---------------------------------------------


class Copier:
    """shutil.copyfile that can fail like a dropped Drive mount: `fail[name]` times, then works."""

    def __init__(self, fail=None):
        self.fail, self.copied = dict(fail or {}), []

    def __call__(self, src, dst):
        name = Path(src).name
        if self.fail.get(name, 0):
            self.fail[name] -= 1
            raise ConnectionAbortedError(103, "Software caused connection abort", str(src))
        self.copied.append(name)
        shutil.copyfile(src, dst)


@pytest.fixture
def drive(tmp_path, make_sam3_archive):
    folder = tmp_path / "drive/labels/sam3"
    for clip in ("clipA", "clipB", "clipC"):
        make_sam3_archive(folder, "train", clip)
    return folder


def test_mirror_copies_config_and_only_the_clips_asked_for(drive, tmp_path):
    dest = tmp_path / "local/archives/sam3"
    got = mirror(drive, dest, ["clipA", "clipB", "clipX"], copy=Copier(), sleep=lambda s: None)
    assert sorted(p.name for p in dest.iterdir()) == ["clipA.tar", "clipB.tar", "config.json"]
    assert (dest / "clipA.tar").read_bytes() == (drive / "clipA.tar").read_bytes()
    assert got == {"copied": 2, "skipped": 0, "missing": ["clipX"]}


def test_mirror_skips_finished_copies(drive, tmp_path):
    dest = tmp_path / "local"
    mirror(drive, dest, ["clipA", "clipB"], copy=Copier(), sleep=lambda s: None)
    again = Copier()
    got = mirror(drive, dest, ["clipA", "clipB", "clipC"], copy=again, sleep=lambda s: None)
    assert again.copied == ["config.json", "clipC.tar"]  # config.json always, it is tiny
    assert got["skipped"] == 2 and got["copied"] == 1


def test_mirror_retries_when_drive_drops(drive, tmp_path):
    waits = []
    copier = Copier(fail={"clipA.tar": 2})
    mirror(drive, tmp_path / "local", ["clipA"], copy=copier, sleep=waits.append, wait=10)
    assert (tmp_path / "local/clipA.tar").exists()
    assert waits == [10, 20]
    assert not list((tmp_path / "local").glob("*.part"))  # no half copies left


def test_mirror_stops_with_remount_instructions_and_keeps_finished_copies(drive, tmp_path):
    copier = Copier(fail={"clipB.tar": 99})
    with pytest.raises(DriveError, match="remount"):
        mirror(drive, tmp_path / "local", ["clipA", "clipB"], copy=copier, sleep=lambda s: None)
    assert (tmp_path / "local/clipA.tar").exists()
    assert not (tmp_path / "local/clipB.tar").exists()


def test_mirror_without_config_json_says_so(tmp_path):
    (tmp_path / "drive").mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        mirror(tmp_path / "drive", tmp_path / "local", ["clipA"], sleep=lambda s: None)
