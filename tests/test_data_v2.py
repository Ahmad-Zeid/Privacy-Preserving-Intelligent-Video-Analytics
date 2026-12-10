"""Split v2, selective pose migration and the data gate on tiny synthetic inputs (CPU, no data).

These only check the logic; the gate itself runs on the real MEVA data (hz-data-v2.ipynb)."""

import json
from pathlib import Path

import numpy as np
import pytest

from behavior.actions.data_gate import g3_manifest, window_pose_stats
from behavior.actions.pose_migrate import identity_diff, migrate, verify
from behavior.actions.split_v2 import check_invariance, compare, derive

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


def test_split_v2_rebuild_changes_only_the_actor_and_keeps_no_person_rows():
    v1 = [_row("w0", 5), _row("w1", 7, "val"), _row("w2", 9)]
    v2, ch = derive(v1, {"w0": 13, "w1": 7, "w2": None})
    assert [r["actor_id"] for r in v2] == ["13", "7", "9"]  # no person: v1's actor kept (as P2)
    assert ch == {"changed_actor": ["w0"], "no_person_actor": ["w2"]}
    inv = check_invariance(v1, v2)
    assert inv["ok"] and inv["actor_changed_by_split"] == {"train": 1, "val": 0, "test": 0}
    assert not check_invariance(v1, [dict(v2[0], label="carry"), *v2[1:]])["ok"]
    assert not check_invariance(v1, v2[:2])["ok"]  # lost w2
    assert not check_invariance(v1, [v2[1], v2[0], v2[2]])["ok"]  # order changed
    assert compare(v2, v2)["ok"]
    c = compare(v2, [dict(v2[0], actor_id="5"), *v2[1:]])
    assert not c["ok"] and c["examples"] == [("w0", "actor_id")]


def test_build_manifest_skips_no_person_rows_and_never_lists_people_as_objects(tmp_path):
    import csv
    import subprocess
    import sys

    root = tmp_path / "data"
    _kpf(root / "meva-data-repo/annotation", "c")
    (root / "meva-data-repo/annotation/c.types.yml").write_text(
        "- { types: { id1: 1, cset3: { person: 1.0 } } }\n"
        "- { types: { id1: 2, cset3: { bag: 1.0 } } }\n"
        "- { types: { id1: 3, cset3: { Person: 1.0 } } }\n"  # any capitalisation
        "- { types: { id1: 4, cset3: { vehicle: 1.0 } } }\n"
    )
    splits = tmp_path / "splits"
    splits.mkdir()
    fields = ["window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label"]
    for s, rs in {
        "train": [
            ["w0", "c", "1", "1", "30", "36", "pick_up"],
            ["w1", "c", "2", "4", "30", "36", "stand_up"],
        ],
        "val": [],
        "test": [],
    }.items():
        with open(splits / f"{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(rs)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "data/scripts/build_manifest.py"),
            "--data-root",
            str(root),
            "--splits",
            str(splits),
            "--version",
            "t",
        ],
        check=True,
        capture_output=True,
    )
    out = (root / "manifests/meva_windows_t.jsonl").read_text()
    rows = [json.loads(x) for x in out.splitlines()]
    assert [r["sample_id"] for r in rows] == ["w0"]  # w1's actor is a vehicle: skipped
    person_boxes = ([10, 20, 50, 120], [200, 20, 240, 120])
    assert all(b not in person_boxes for c in rows[0]["object_candidates"] for b in c)
    i = rows[0]["frames"].index(30)  # the window is padded to 3.2 s around the activity
    assert rows[0]["object_candidates"][i] == [[60, 100, 70, 110]]  # the bag only
    assert rows[0]["person_boxes"][i] == [10, 20, 50, 120]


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
    assert not g3_manifest([wrong_actor], split, tmp_path / "ann")["pose_inputs_ok"]
    assert (
        g3_manifest([wrong_actor], split, tmp_path / "ann")["rows_person_boxes_not_the_actor"] == 1
    )


def test_g3_separates_actor_box_errors_from_object_tracks_with_the_same_box(tmp_path):
    _kpf(tmp_path / "ann", "c")
    split = [_row("w0", 1)]
    bag = [[60, 100, 70, 110]]
    good = dict(_man("w0", [BOX] * 3, [bag] * 3), clip_id="c")
    # the builder put the actor's own box among the objects: no object track has it -> error
    bad = dict(good, object_candidates=[bag + [BOX], bag, bag])
    r = g3_manifest([bad], split, tmp_path / "ann")
    assert not r["ok"] and r["actor_box_as_object_errors"] == ["w0"]
    assert r["pose_inputs_ok"]  # pose extraction may go on; training stays blocked (ok False)
    assert r["actor_box_coincides_with_object_track"] == []
    # MEVA annotated an object (track 4) with exactly the actor's box at frame 30 -> reported only
    geom = tmp_path / "ann" / "c.geom.yml"
    geom.write_text(
        geom.read_text() + "- { geom: { id0: 9, id1: 4, ts0: 30, g0: 10 20 50 120 } }\n"
    )
    types = tmp_path / "ann" / "c.types.yml"
    types.write_text(types.read_text() + "- { types: { id1: 4, cset3: { Bag: 1.0 } } }\n")
    r = g3_manifest([bad], split, tmp_path / "ann")
    assert r["ok"] and r["actor_box_as_object_errors"] == []
    (a,) = r["actor_box_coincides_with_object_track"]
    assert a["window"] == "w0" and a["frames"] == [30] and a["object_tracks"] == [[4, "bag"]]
    assert r["windows_with_own_box_among_objects"] == 1  # still counted, for the record
    assert not g3_manifest([bad], split, None)["ok"]  # without annotations: cannot tell, fails


def test_g3_accounts_for_every_split_row_missing_from_the_manifest(tmp_path):
    _kpf(tmp_path / "ann", "c")
    good = dict(_man("w0", [BOX] * 3, [[[60, 100, 70, 110]]] * 3), clip_id="c")
    no_track = dict(_row("w1", 1), start_frame="900", end_frame="910")  # actor not in the window
    r = g3_manifest([good], [_row("w0", 1), no_track, _row("w9", 2)], tmp_path / "ann", ["w9"])
    assert r["ok"] and r["split_rows_not_in_manifest_ids"] == ["w1", "w9"]
    (s,) = r["split_rows_skipped_too_few_actor_boxes"]
    assert s["window"] == "w1" and s["actor_boxes"] == 0
    r = g3_manifest([good], [_row("w0", 1), _row("w2", 1)], tmp_path / "ann")  # w2 is buildable
    assert not r["ok"] and r["split_rows_missing_unexplained"] == ["w2"]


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


def test_g5_tail_rule_gates_changed_windows_and_reports_the_rest():
    from behavior.actions.data_gate import g5_g6

    th = {"low_conf": 0.2, "max_low_conf_share": 0.05, "min_class_median_conf": 0.35,
          "min_class_median_confident_joints": 10, "min_class_median_in_box": 0.95,
          "low_conf_share_gates": "actor_changed"}  # fmt: skip

    def win(conf):
        return {"split": "val", "label": "exit", "posed_frames": 8, "mean_conf": conf,
                "confident_joints": 14, "in_box": 1.0, "box_h_over_w": 2.0}  # fmt: skip

    rep = {f"s{i}": win(0.1 if i < 3 else 0.5) for i in range(10)}  # 3 hard windows, unchanged
    rep.update({f"c{i}": win(0.5) for i in range(10)})
    groups = {
        "actor_changed": {f"c{i}" for i in range(10)},
        "actor_same": {f"s{i}" for i in range(10)},
    }
    out = g5_g6(rep, th, groups)
    assert out["ok"] and out["fails"] == []
    assert out["reported"] == ["G5 val/exit: 15.0% windows below 0.2",
                               "G5 val/exit/actor_same: 30.0% windows below 0.2"]  # fmt: skip
    assert out["table"]["val/exit"]["windows"] == 20  # every window kept
    assert out["table"]["val/exit/actor_same"]["low_conf_windows"] == 3
    rep["c0"] = win(0.1)  # a re-extracted window below 0.2: 10 % > 5 % fails the gate
    assert g5_g6(rep, th, groups)["fails"] == ["G5 val/exit/actor_changed: 10.0% windows below 0.2"]
    th.pop("low_conf_share_gates")  # without the amendment the split x class tail gates, as before
    assert not g5_g6(rep, th, groups)["ok"]
