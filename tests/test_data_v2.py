"""Split v2, selective pose migration and the data gate on tiny synthetic inputs (CPU, no data).

These only check the logic; the gate itself runs on the real MEVA data (hz-data-v2.ipynb)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from behavior.actions.data_gate import g3_manifest, window_pose_stats
from behavior.actions.pose_migrate import identity_diff, migrate, verify
from behavior.actions.split_v2 import check_invariance, derive

ROOT = Path(__file__).resolve().parents[1]
PM = "rtmpose-m"


def _row(w, actor, split="train", label="pick_up"):
    return {
        "window_id": w,
        "clip_id": "c",
        "act_id": "1",
        "actor_id": str(actor),
        "start_frame": "30",
        "end_frame": "60",
        "label": label,
        "split": split,
    }


def test_split_v2_changes_only_the_actor_and_drops_no_person_rows():
    v1 = [_row("w0", 5), _row("w1", 7, "val"), _row("w2", 9)]
    v2, ch = derive(v1, {"w0": 13, "w1": 7, "w2": None})
    assert [r["actor_id"] for r in v2] == ["13", "7"]
    assert ch == {"changed_actor": ["w0"], "dropped_no_person_actor": ["w2"]}
    assert check_invariance(v1, v2, ch["dropped_no_person_actor"])["ok"]
    moved = [dict(v2[0], label="carry"), v2[1]]
    bad = check_invariance(v1, moved, ["w2"])
    assert not bad["ok"] and "fixed column" in bad["problems"][0]
    assert not check_invariance(v1, v2[:1], ["w2"])["ok"]  # lost w1


def test_build_manifest_person_type_is_case_insensitive():
    spec = importlib.util.spec_from_file_location("bm", ROOT / "data/scripts/build_manifest.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    assert bm.is_person("person") and bm.is_person("Person") and not bm.is_person("bag")
    assert not bm.is_person(None)


# ------------------------------------------------------------------ pose migration

BOX = [10.0, 20.0, 50.0, 120.0]


def _man(sid, boxes, cands, label="pick_up", split="train", span=(30, 60)):
    return {
        "sample_id": sid,
        "video": "meva/c.r13.avi",
        "split": split,
        "label": label,
        "frames": [30, 33, 36],
        "person_boxes": boxes,
        "object_candidates": cands,
        "object_source": "gt_all_objects",
        "activity_span": list(span),
    }


def _old_npz(path, row, kpts_value=0.5):
    from behavior.actions.pose_extract import _boxes, _candidates

    np.savez_compressed(
        path,
        times=np.asarray(row["frames"], float) / 30.0,
        kpts=np.full((3, 17, 3), kpts_value, np.float32),
        person_boxes=_boxes(row["person_boxes"]),
        object_candidates=_candidates(row["object_candidates"]),
        frames=np.asarray(row["frames"]),
        label=row["label"],
        split=row["split"],
        video=row["video"],
        object_source=row["object_source"],
        pose_model=PM,
        activity_t=np.asarray(row["activity_span"], float) / 30.0,
    )


def test_identity_diff_names_each_changed_input(tmp_path):
    row = _man("w0", [BOX, None, BOX], [[], [BOX], []])
    _old_npz(tmp_path / "w0.npz", row)
    with np.load(tmp_path / "w0.npz") as z:
        assert identity_diff(z, row, PM) == []
        assert identity_diff(z, dict(row, person_boxes=[BOX, BOX, BOX]), PM) == ["person_boxes"]
        assert identity_diff(z, dict(row, label="carry"), PM) == ["label"]
        assert identity_diff(z, row, "other-model") == ["pose_model"]
        assert identity_diff(z, dict(row, activity_span=[30, 63]), PM) == ["activity_span"]
        assert identity_diff(z, dict(row, frames=[30, 33, 39]), PM) == ["frames"]


def test_migration_reuses_only_identical_inputs_and_keeps_versions_apart(tmp_path):
    old, new = tmp_path / "v1", tmp_path / "v2"
    old.mkdir()
    obj = [60.0, 100.0, 70.0, 110.0]
    v1 = [
        _man("same", [BOX] * 3, [[BOX, obj]] * 3),  # v1 listed the person among the objects
        _man("moved", [obj] * 3, [[obj]] * 3),  # v1 actor was the object
    ]
    for r in v1:
        _old_npz(old / f"{r['sample_id']}.npz", r)
    v2 = [
        _man("same", [BOX] * 3, [[obj]] * 3),
        _man("moved", [BOX] * 3, [[obj]] * 3),
        _man("new", [BOX] * 3, [[]] * 3),
        _man("t", [BOX] * 3, [[]] * 3, split="test"),
    ]
    mf = tmp_path / "m.jsonl"
    mf.write_text("".join(json.dumps(r) + "\n" for r in v2))
    before = {p.name: p.read_bytes() for p in old.iterdir()}

    with pytest.raises(ValueError):
        migrate(mf, old, old, pose_model=PM)
    log = migrate(mf, old, new, pose_model=PM)
    assert log["counts"] == {"reused": 1, "extract": 2}
    assert log["extract_reasons"] == {"person_boxes": 1, "no_old_file": 1}
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before  # v1 untouched
    with np.load(old / "same.npz") as a, np.load(new / "same.npz") as b:
        assert np.array_equal(a["kpts"], b["kpts"]) and np.array_equal(a["times"], b["times"])
        assert b["object_candidates"].shape == (3, 1, 4)  # v2 candidates, person removed

    rep = verify(mf, new, pose_model=PM)
    assert not rep["ok"] and rep["n_missing"] == 2 and rep["n_mismatched"] == 0
    for r in v2[1:3]:  # stand-in for pose_extract on the missing rows
        _old_npz(new / f"{r['sample_id']}.npz", r, kpts_value=0.6)
    assert verify(mf, new, pose_model=PM)["ok"]
    _old_npz(new / "new.npz", dict(v2[2], label="carry"))  # a stale or wrong file is caught
    assert verify(mf, new, pose_model=PM)["mismatched"] == {"new": ["label"]}
    assert migrate(mf, old, new, pose_model=PM)["counts"]["reused"] == 1  # resumable


# ------------------------------------------------------------------ gate checks


def _kpf(d: Path, clip: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{clip}.types.yml").write_text(
        "- { types: { id1: 1, cset3: { person: 1.0 } } }\n"
        "- { types: { id1: 2, cset3: { bag: 1.0 } } }\n"
        "- { types: { id1: 3, cset3: { person: 1.0 } } }\n"
    )
    lines = []
    for f in (30, 33, 36):
        lines += [
            f"- {{ geom: {{ id0: 0, id1: 1, ts0: {f}, g0: 10 20 50 120 }} }}",
            f"- {{ geom: {{ id0: 1, id1: 2, ts0: {f}, g0: 60 100 70 110 }} }}",
            f"- {{ geom: {{ id0: 2, id1: 3, ts0: {f}, g0: 200 20 240 120 }} }}",
        ]
    (d / f"{clip}.geom.yml").write_text("\n".join(lines) + "\n")


def test_g3_flags_person_boxes_among_objects_and_wrong_actor_boxes(tmp_path):
    _kpf(tmp_path / "ann", "c")
    split = [dict(_row("w0", 1), start_frame="30", end_frame="60")]
    good = dict(_man("w0", [BOX] * 3, [[[60, 100, 70, 110]]] * 3), clip_id="c")
    assert g3_manifest([good], split, tmp_path / "ann")["ok"]
    other_person = dict(good, object_candidates=[[[60, 100, 70, 110], [200, 20, 240, 120]]] * 3)
    r = g3_manifest([other_person], split, tmp_path / "ann")
    assert not r["ok"] and r["object_candidates_not_from_an_object_track"] == 3
    own = dict(good, object_candidates=[[BOX]] * 3)
    assert g3_manifest([own], split, None)["windows_with_own_box_among_objects"] == 1
    wrong_actor = dict(good, person_boxes=[[200, 20, 240, 120]] * 3)
    assert (
        g3_manifest([wrong_actor], split, tmp_path / "ann")["rows_person_boxes_not_the_actor"] == 1
    )


def test_window_pose_stats_separates_person_like_and_object_like_poses():
    boxes = np.array([BOX] * 4, float)
    k = np.zeros((4, 17, 3))
    k[:, :, 0], k[:, :, 1], k[:, :, 2] = 30, 70, 0.8  # all joints inside the box, confident
    k[3] = np.nan  # one frame without pose
    s = window_pose_stats({"kpts": k, "person_boxes": boxes}, 0.3, 0.1)
    assert s["posed_frames"] == 3 and s["confident_joints"] == 17 and s["in_box"] == 1.0
    assert s["box_h_over_w"] == pytest.approx(2.5)
    k[:3, :, 2] = 0.1  # an object crop: RTMPose returns low scores
    s = window_pose_stats({"kpts": k, "person_boxes": boxes}, 0.3, 0.1)
    assert s["confident_joints"] == 0 and np.isnan(s["in_box"])
