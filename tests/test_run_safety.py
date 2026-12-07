"""RunLock (one writer per experiment folder) and the verified local pose cache."""

import json
import subprocess
import sys
import time

import numpy as np
import pytest

from behavior.actions import pose_cache, runlock
from behavior.actions.runlock import RunLock, RunLocked

FAST = {"heartbeat_s": 0.2, "settle_s": 0}


def _hold_in_subprocess(d, seconds):
    pytest.importorskip("psutil")  # needed to clean up the holder
    code = (
        "import time; from behavior.actions.runlock import RunLock\n"
        f"with RunLock(r'{d}', heartbeat_s=0.2, settle_s=0):\n"
        f"    print('held', flush=True); time.sleep({seconds})\n"
    )
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    return p


def _kill_tree(p):  # sys.executable may be a launcher (uv on Windows) whose child holds the lock
    psutil = pytest.importorskip("psutil")
    for c in psutil.Process(p.pid).children(recursive=True):
        c.kill()
        c.wait()
    p.kill()
    p.wait()


def test_second_writer_is_refused_while_the_first_lives(tmp_path):
    p = _hold_in_subprocess(tmp_path, 30)
    try:
        with pytest.raises(RunLocked), RunLock(tmp_path, **FAST):
            pass
    finally:
        _kill_tree(p)


def test_lock_of_a_dead_process_on_this_host_is_taken_over(tmp_path):
    p = _hold_in_subprocess(tmp_path, 30)
    _kill_tree(p)  # like a runtime restart: the holder dies without releasing
    assert (tmp_path / ".lock").exists()
    with RunLock(tmp_path, **FAST) as lock:
        assert json.loads((tmp_path / ".lock").read_text())["token"] == lock.token
    assert not (tmp_path / ".lock").exists()


def test_lock_with_an_old_heartbeat_is_stale_even_from_another_host(tmp_path):
    old = {"host": "other-vm", "pid": 1, "token": "x", "heartbeat": time.time() - 3600}
    (tmp_path / ".lock").write_text(json.dumps(old))
    with RunLock(tmp_path, stale_s=600, **FAST):
        pass
    old["heartbeat"] = time.time()  # live elsewhere: refused
    (tmp_path / ".lock").write_text(json.dumps(old))
    with pytest.raises(RunLocked), RunLock(tmp_path, stale_s=600, **FAST):
        pass


def test_lock_is_reentrant_and_detects_a_takeover(tmp_path):
    with RunLock(tmp_path, **FAST) as outer:
        with RunLock(tmp_path, **FAST) as inner:  # run_study -> train() on the same folder
            assert inner is outer
        assert (tmp_path / ".lock").exists()  # inner exit keeps the outer lock
        runlock.check(tmp_path)
        other = {"host": "x", "pid": 1, "token": "intruder", "heartbeat": time.time()}
        (tmp_path / ".lock").write_text(json.dumps(other))
        with pytest.raises(RunLocked):
            runlock.check(tmp_path)
    assert json.loads((tmp_path / ".lock").read_text())["token"] == "intruder"  # not deleted


def _pose_dir(d, rows):
    d.mkdir()
    for sid, split, label in rows:
        np.savez_compressed(d / f"{sid}.npz", split=split, label=label, kpts=np.zeros((3, 17, 3)))
    lines = [json.dumps({"sample_id": s, "split": sp, "label": lb}) for s, sp, lb in rows]
    (d / "manifest_train-val.jsonl").write_text("\n".join(lines) + "\n")


ROWS = [("w0", "train", "carry"), ("w1", "val", "sit_down"), ("w2", "train", "pick_up")]


def test_pose_cache_copies_verifies_and_reuses(tmp_path):
    src, dst = tmp_path / "drive", tmp_path / "local"
    _pose_dir(src, ROWS)
    a = pose_cache.cache_poses(src, dst, "manifest_train-val.jsonl", workers=2)
    assert (a["n_files"], a["copied"]) == (4, 4)
    for n in ("w0.npz", "manifest_train-val.jsonl"):
        assert (dst / n).read_bytes() == (src / n).read_bytes()
    keys = [pose_cache.sample_key(*r) for r in ROWS]
    assert a["dataset_fingerprint"] == pose_cache.dataset_fingerprint(keys)

    b = pose_cache.cache_poses(src, dst, "manifest_train-val.jsonl", workers=2)
    assert b["copied"] == 0 and b["content_fingerprint"] == a["content_fingerprint"]

    (dst / "w1.npz").write_bytes(b"corrupted")  # a damaged local file is re-copied
    (dst / "stray.npz").write_bytes(b"x")  # not in the source: removed
    c = pose_cache.cache_poses(src, dst, "manifest_train-val.jsonl", workers=2)
    assert c["copied"] == 1 and c["content_fingerprint"] == a["content_fingerprint"]
    assert not (dst / "stray.npz").exists()


def test_pose_cache_refuses_poses_that_do_not_match_the_manifest(tmp_path):
    src = tmp_path / "drive"
    _pose_dir(src, ROWS)
    (src / "w2.npz").unlink()  # extraction incomplete
    with pytest.raises(pose_cache.CacheError, match="1 missing"):
        pose_cache.cache_poses(src, tmp_path / "a", "manifest_train-val.jsonl", workers=2)
    np.savez_compressed(src / "w2.npz", split="val", label="pick_up", kpts=np.zeros(1))
    with pytest.raises(pose_cache.CacheError, match="relabelled"):  # split changed
        pose_cache.cache_poses(src, tmp_path / "b", "manifest_train-val.jsonl", workers=2)
