"""Kaggle runtime: Drive mirror, rclone install, config, visual sign-off helpers (CPU, no data).

The last test runs real rclone against a local folder standing in for Drive; it is skipped where
rclone is not on PATH (the Kaggle smoke test runs it)."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from behavior.actions import drive_mirror as dm

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/actions/kaggle.yaml"


def test_kaggle_config_is_valid_and_covers_the_driver_sequences():
    cfg = dm.load_config(CFG)
    driver = yaml.safe_load(open(ROOT / "configs/actions/p1_driver.yaml"))["sequences"]
    for name in ("data-v2", "thinning-checks", "thinning"):
        assert name in cfg["sequences"] and name in driver
    assert not cfg["sequences"]["data-v2"]["gpu"] and cfg["sequences"]["thinning"]["gpu"]
    bad = json.loads(json.dumps(cfg))
    bad["sequences"]["data-v2"]["push"].append("poses/rtmpose-m-v1")
    with pytest.raises(ValueError, match="read-only"):
        dm.check_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["sequences"]["thinning"]["pull"].append("../secrets")
    with pytest.raises(ValueError, match="relative"):
        dm.check_config(bad)


def _release(version="v9"):
    name = f"rclone-{version}-linux-amd64"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{name}/rclone", b"#!/bin/sh\n")
    blob = buf.getvalue()
    return {
        "SHA256SUMS": f"{hashlib.sha256(blob).hexdigest()}  {name}.zip\n".encode(),
        f"{name}.zip": blob,
    }


def test_rclone_install_falls_back_from_the_official_site_to_github(tmp_path, monkeypatch):
    monkeypatch.setattr(dm.shutil, "which", lambda name: None)
    files, seen = _release(), []

    def fetch(url):  # downloads.rclone.org refuses (as seen on Kaggle), GitHub serves the release
        seen.append(url)
        if url.startswith("https://downloads.rclone.org"):
            raise OSError("HTTP Error 403: Forbidden")
        return files[url.rsplit("/", 1)[1]]

    assert dm.install_rclone("v9", tmp_path / "ok", fetch, apt=False).read_bytes() == b"#!/bin/sh\n"
    assert seen[-1].startswith("https://github.com/rclone/rclone/releases/download/v9/")
    files["rclone-v9-linux-amd64.zip"] += b"tampered"
    with pytest.raises(RuntimeError, match="does not match"):
        dm.install_rclone("v9", tmp_path / "bad", lambda u: files[u.rsplit("/", 1)[1]], apt=False)


def test_rclone_install_uses_apt_when_no_download_works(tmp_path, monkeypatch):
    calls, installed = [], {"rclone": False}
    which = lambda name: "/usr/bin/rclone" if installed["rclone"] else None  # noqa: E731
    monkeypatch.setattr(dm.shutil, "which", which)

    def run(cmd, **kw):
        calls.append(cmd)
        if "install" in cmd:
            installed["rclone"] = True
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def refuse(url):
        raise OSError("HTTP Error 403: Forbidden")

    assert dm.install_rclone("v9", tmp_path, refuse, run=run) == Path("/usr/bin/rclone")
    assert [c[c.index("apt-get") + 1] for c in calls] == ["update", "install"]
    installed["rclone"] = True  # an rclone already on PATH is used as is, nothing downloaded
    assert dm.install_rclone("v9", tmp_path / "x", refuse, apt=False) == Path("/usr/bin/rclone")
    installed["rclone"] = False
    fail = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 100, "", "E: no network")  # noqa: E731
    with pytest.raises(RuntimeError, match="apt-get"):
        dm.install_rclone("v9", tmp_path / "y", refuse, run=fail)


def test_rclone_conf_needs_a_refresh_token_and_is_private(tmp_path):
    with pytest.raises(ValueError, match="refresh_token"):
        dm.write_rclone_conf(tmp_path / "c", "g", "F", json.dumps({"access_token": "a"}))
    p = dm.write_rclone_conf(tmp_path / "c", "g", " F1 ", json.dumps({"refresh_token": "r"}))
    text = p.read_text()
    assert "[g]" in text and "root_folder_id = F1" in text and '"refresh_token": "r"' in text
    assert "client_id" not in text
    if os.name == "posix":
        assert p.stat().st_mode & 0o777 == 0o600


class FakeRclone:
    """Records commands; lsjson answers from `kinds` (old=True: an rclone without --stat)."""

    def __init__(self, kinds=None, fail=(), old=False):
        self.cmds, self.kinds, self.fail, self.old = [], kinds or {}, set(fail), old

    def __call__(self, cmd, **kw):
        self.cmds.append(cmd)
        verb = cmd[3]
        if verb in self.fail:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        if verb == "lsjson" and cmd[4] != "--stat":  # list a folder (old rclone path)
            parent = cmd[4].split(":", 1)[1]
            kids = [
                {"Name": r.rsplit("/", 1)[-1], "IsDir": k == "dir"}
                for r, k in self.kinds.items()
                if (r.rsplit("/", 1)[0] if "/" in r else "") == parent
            ]
            return subprocess.CompletedProcess(cmd, 0, json.dumps(kids), "")
        if verb == "lsjson" and self.old:
            return subprocess.CompletedProcess(cmd, 1, "", "Error: unknown flag: --stat")
        if verb == "lsjson":
            k = self.kinds.get(cmd[5].split(":", 1)[1])
            if k is None:
                return subprocess.CompletedProcess(cmd, 3, "", "directory not found")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"IsDir": k == "dir"}), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _mirror(tmp_path, fake):
    return dm.DriveMirror("rclone", "c.conf", "g", tmp_path / "data", ["--fast-list"],
                          ["poses/rtmpose-m-v1"], runner=fake)  # fmt: skip


def test_mirror_only_copies_and_refuses_read_only_folders(tmp_path):
    fake = FakeRclone({"poses/rtmpose-m-v2": "dir", "a.txt": "file"})
    m = _mirror(tmp_path, fake)
    assert m.pull("results/none")["state"] == "absent on Drive"
    m.pull("poses/rtmpose-m-v2", files=["w1.npz"])
    m.pull("a.txt")
    (tmp_path / "data/poses/rtmpose-m-v2/w1.npz").write_bytes(b"x")
    assert m.push("poses/rtmpose-m-v2")["state"] == "pushed"
    assert m.push("results/nothing-here")["state"] == "nothing local"
    with pytest.raises(PermissionError):
        m.push("poses/rtmpose-m-v1")
    with pytest.raises(PermissionError):
        m.push("poses")  # would include the read-only v1 folder
    verbs = [c[3] for c in fake.cmds]
    assert set(verbs) <= {"lsjson", "copy", "copyto"}  # never sync, move, delete or purge
    copy_in = next(c for c in fake.cmds if c[3] == "copy" and c[4].startswith("g:"))
    assert "--files-from" in copy_in and "--fast-list" in copy_in
    (tmp_path / "data/a.txt").write_text("a")
    m.push("a.txt")  # a single file is pushed without the *.part filter (rclone refuses it)
    file_push = next(c for c in fake.cmds if c[3] == "copyto" and c[5] == "g:a.txt")
    assert "--exclude" not in file_push
    push = next(c for c in fake.cmds if c[3] == "copy" and c[5].startswith("g:"))
    assert push[5] == "g:poses/rtmpose-m-v2" and "*.part" in push


def test_kind_works_with_an_old_rclone_without_lsjson_stat(tmp_path):
    fake = FakeRclone({"poses": "dir", "poses/rtmpose-m-v2": "dir", "pin.txt": "file"}, old=True)
    m = _mirror(tmp_path, fake)
    assert m.kind("poses/rtmpose-m-v2") == "dir" and m.kind("pin.txt") == "file"
    assert m.kind("results/data-v2") is None


def test_autosync_pushes_during_the_run_and_once_more_on_failure(tmp_path):
    fake = FakeRclone()
    m = _mirror(tmp_path, fake)
    (tmp_path / "data/out").mkdir(parents=True)
    with pytest.raises(KeyError):
        with m.autosync(["out"], every_s=0.05) as st:
            import time

            time.sleep(0.3)
            raise KeyError("notebook failed")
    assert st["pushes"] >= 2 and st["final"] == "ok"
    bad = _mirror(tmp_path, FakeRclone(fail={"copy"}))
    with pytest.raises(RuntimeError, match="final push"):
        with bad.autosync(["out"], every_s=60, retry_s=0) as bad_state:
            pass
    assert bad_state["final"].startswith("FAILED")


def test_resource_check_names_each_shortfall():
    res = {"disk_free_gb": {"/tmp/p1": 4.0}, "ram_gb": 8.0, "gpus": []}
    p = dm.check_resources(res, "/tmp/p1", {"min_free_gb": 10, "gpu": True}, 12)
    assert len(p) == 3
    ok = {"disk_free_gb": {"/tmp/p1": 60.0}, "ram_gb": 30.0, "gpus": ["Tesla T4 15 GB"]}
    assert dm.check_resources(ok, "/tmp/p1", {"min_free_gb": 10, "gpu": True}, 12) == []


def test_visual_signoff_cells_are_found_and_take_only_a_boolean():
    nb = ROOT / "notebooks/team2/hz-data-v2.ipynb"
    crops = dm.notebook_cell(nb, tag="person-images")
    assert "GATE_RUN" in crops and "plt.show()" in crops
    cfg_cell = dm.notebook_cell(nb, startswith="# 3. Config and the run folder")
    assert "P1_POSE_CACHE" in cfg_cell
    sign = dm.notebook_cell(nb, startswith="VISUAL_OK = None")
    assert dm.set_visual_ok(sign, True).startswith("VISUAL_OK = True  #")
    with pytest.raises(ValueError):
        dm.set_visual_ok(sign, None)


@pytest.mark.parametrize(
    "nb", ["hz-data-v2", "hz-thinning-checks", "hz-thinning-study"]
)  # fmt: skip
def test_driven_notebooks_take_repo_and_data_root_from_the_driver(nb):
    src = json.loads((ROOT / f"notebooks/team2/{nb}.ipynb").read_text(encoding="utf-8"))
    setup = "".join("".join(c["source"]) for c in src["cells"][:4])
    assert 'os.environ.get("P1_REPO", "/content/repo")' in setup
    assert 'DATA_ROOT = os.environ["DATA_ROOT"]' in setup
    assert "drive.mount" in setup  # Colab, launched by hand, still mounts Drive


@pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")
def test_real_rclone_against_a_local_folder(tmp_path):
    drive = tmp_path / "drive"
    (drive / "poses/v2").mkdir(parents=True)
    (drive / "poses/v2/a.npz").write_bytes(b"a")
    (drive / "poses/v2/b.npz").write_bytes(b"b")
    (drive / "pin.txt").write_text("421841a")
    conf = tmp_path / "rclone.conf"
    # paths relative to the runner's cwd (the stand-in Drive); not "g:", a drive letter on Windows
    conf.write_text("[drv]\ntype = local\n")

    def run_in_drive(cmd, **kw):
        return subprocess.run(cmd, cwd=drive, **kw)

    m = dm.DriveMirror(shutil.which("rclone"), conf, "drv", tmp_path / "data", ["--retries=1"],
                       ["poses/v1"], runner=run_in_drive)  # fmt: skip
    assert m.kind("poses/v2") == "dir" and m.kind("pin.txt") == "file" and m.kind("nope") is None
    assert m.pull("nope")["state"] == "absent on Drive"
    assert m.pull("poses/v2", files=["b.npz"])["local_files"] == 1
    assert m.pull("pin.txt")["state"] == "pulled"
    assert (tmp_path / "data/pin.txt").read_text() == "421841a"
    assert m.size("poses/v2") == {"files": 2, "gb": 0.0}
    (tmp_path / "data/results/r").mkdir(parents=True)
    (tmp_path / "data/results/r/gate.json").write_text("{}")
    (tmp_path / "data/results/r/x.part").write_text("partial")
    m.push("results")
    assert (drive / "results/r/gate.json").exists() and not (drive / "results/r/x.part").exists()
    assert m.md5("results/r/gate.json") == hashlib.md5(b"{}").hexdigest()
    (tmp_path / "data/results/one.json").write_text("1")
    assert m.push("results/one.json")["state"] == "pushed"  # a single file: no filter allowed
    assert (drive / "results/one.json").read_text() == "1"
    (tmp_path / "data/results/r/gate.json").unlink()
    m.push("results")
    assert (drive / "results/r/gate.json").exists()  # copy never deletes on Drive


def test_smoke_reports_each_failing_test_from_the_junit_xml(tmp_path):
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<testsuites><testsuite name="pytest">'
        '<testcase classname="tests.test_a" name="test_ok"/>'
        '<testcase classname="tests.test_a" name="test_bad">'
        '<failure message="assert 1 == 2">long traceback ... E assert 1 == 2</failure></testcase>'
        '<testcase classname="tests.test_b" name="test_setup">'
        '<error message="fixture failed">boom</error></testcase>'
        "</testsuite></testsuites>"
    )
    f = dm.pytest_failures(xml)
    assert [(x["test"], x["kind"]) for x in f] == [
        ("tests.test_a::test_bad", "failure"),
        ("tests.test_b::test_setup", "error"),
    ]
    assert f[0]["message"] == "assert 1 == 2" and f[0]["detail"].endswith("E assert 1 == 2")
    assert dm.SMOKE_TESTS[-1] == "tests/test_drive_mirror.py"


# ------------------------------------------------------------------ packs (tar shards)


def _npz(path, value):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, kpts=np.full((2, 17, 3), value, np.float32))


def _age(path, seconds):
    t = path.stat().st_mtime - seconds
    os.utime(path, (t, t))


def test_packs_round_trip_with_a_sha256_per_file_newest_first(tmp_path):
    src, packs, out = tmp_path / "v2", tmp_path / "packs", tmp_path / "out"
    for i in range(5):
        _npz(src / f"w{i}.npz", i)
        _age(src / f"w{i}.npz", 100 - i)  # w4 newest
    (src / "manifest.jsonl").write_text("{}\n")
    _age(src / "manifest.jsonl", 200)
    (src / "w9.tmp.npz").write_bytes(b"migration temp file")
    (src / "w8.npz").write_bytes(b"PK\x03\x04 half-written npz")
    _age(src / "w8.npz", 100)
    _npz(src / "w7.npz", 7)  # just written: waits for the next round (settle_s)
    shards = dm.pack_new(src, packs, max_files=2, settle_s=10)
    assert [s["files"] for s in shards] == [2, 2, 2]
    first = dm.shard_index(packs / shards[0]["shard"])
    assert set(first) == {"w4.npz", "w3.npz"}  # newest first: fresh extraction goes up first
    assert dm.pack_new(src, packs, settle_s=10) == []  # nothing new
    assert dm.unpack(packs, out) == {"files": 6, "written": 6, "kept": 0, "shards": 3}
    for n in ["w0.npz", "w4.npz", "manifest.jsonl"]:
        assert (out / n).read_bytes() == (src / n).read_bytes()
    assert not (out / "w7.npz").exists() and not (out / "w8.npz").exists()
    assert not (out / "w9.tmp.npz").exists()
    assert dm.unpack(packs, out)["kept"] == 6  # resume: verified files are left alone
    _age(src / "w7.npz", 100)
    _npz(src / "w0.npz", 99)  # rewritten: packed again, the later shard wins
    _age(src / "w0.npz", 100)
    assert sum(s["files"] for s in dm.pack_new(src, packs, settle_s=10)) == 2
    dm.unpack(packs, out)
    assert (out / "w0.npz").read_bytes() == (src / "w0.npz").read_bytes()
    assert (out / "w7.npz").exists()


def test_unpack_refuses_a_file_that_does_not_match_its_sha256(tmp_path):
    import tarfile

    src, packs = tmp_path / "v2", tmp_path / "packs"
    _npz(src / "w0.npz", 0)
    _age(src / "w0.npz", 100)
    shard = packs / dm.pack_new(src, packs)[0]["shard"]
    index = dm.shard_index(shard)
    bad = packs / "zz-tampered.tar"
    with tarfile.open(bad, "w") as t:
        for name, data in (("w0.npz", b"not the packed bytes"),
                           (dm.INDEX, json.dumps(index).encode())):  # fmt: skip
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    with pytest.raises(dm.PackError, match="sha256"):
        dm.unpack(packs, tmp_path / "out")


def test_autosync_pushes_each_path_in_its_own_thread(tmp_path):
    import time

    class SlowPoses(FakeRclone):
        def __call__(self, cmd, **kw):
            if cmd[3] == "copy" and cmd[5] == "g:slow":
                time.sleep(1.0)  # a long pose upload
            return super().__call__(cmd, **kw)

    fake = SlowPoses()
    m = _mirror(tmp_path, fake)
    for rel in ("slow", "results"):
        (tmp_path / "data" / rel).mkdir(parents=True)
    with m.autosync(["slow", "results"], every_s=0.05, retry_s=0):
        time.sleep(0.6)
    status = [c for c in fake.cmds if c[3] == "copy" and c[5] == "g:results"]
    assert len(status) >= 4  # status kept going while poses were uploading


def test_packed_config_keeps_packs_out_of_read_only_folders():
    cfg = dm.load_config(CFG)
    assert cfg["packed"]["poses/rtmpose-m-v2"]["loose"] == "ignore"
    bad = json.loads(json.dumps(cfg))
    bad["never_push"].append("packs")
    with pytest.raises(ValueError, match="read-only"):
        dm.check_config(bad)


@pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")
def test_real_rclone_packed_folders(tmp_path):
    drive = tmp_path / "drive"
    for i in range(3):
        _npz(drive / f"poses/v1/w{i}.npz", i)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[drv]\ntype = local\n")

    def run_in_drive(cmd, **kw):
        return subprocess.run(cmd, cwd=drive, **kw)

    packed = {"poses/v1": {"loose": "pull"}, "poses/v2": {"loose": "ignore"}}

    def mirror(root):
        return dm.DriveMirror(shutil.which("rclone"), conf, "drv", root, ["--retries=1"],
                              ["poses/v1"], runner=run_in_drive, packed=packed)  # fmt: skip

    m = mirror(tmp_path / "a")
    first = m.pull("poses/v1")  # no packs on Drive: loose once, packed here
    assert first["state"] == "pulled" and first["packed_now"] == 3 and m.seeded == ["poses/v1"]
    assert m.pull("poses/v2")["state"].startswith("no packs")
    with pytest.raises(PermissionError):
        m.push("poses/v1")  # the loose read-only folder is never written
    _npz(tmp_path / "a/poses/v2/w5.npz", 5)
    _age(tmp_path / "a/poses/v2/w5.npz", 100)
    with m.autosync(["poses/v2"], every_s=60, retry_s=0, packs=m.seeded) as st:
        pass
    assert st["final"] == "ok"
    assert len(list((drive / "packs/poses/v1").glob("*.tar"))) == 1
    assert not (drive / "poses/v2").exists()  # v2 goes up only as packs
    assert sorted(p.name for p in (drive / "poses/v1").iterdir()) == ["w0.npz", "w1.npz", "w2.npz"]

    n = mirror(tmp_path / "b")  # next session: packs only, every file checked
    assert n.pull("poses/v1")["state"] == "unpacked" and n.seeded == []
    got = n.pull("poses/v2")
    assert got["state"] == "unpacked" and got["written"] == 1
    for rel in ("poses/v1/w2.npz", "poses/v2/w5.npz"):
        assert (tmp_path / "b" / rel).read_bytes() == (tmp_path / "a" / rel).read_bytes()
