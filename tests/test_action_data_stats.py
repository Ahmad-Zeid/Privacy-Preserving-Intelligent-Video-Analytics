"""behavior/actions/data_stats.py on tiny synthetic split rows and manifest records (no data)."""

import csv

import pytest

from behavior.actions import data_stats as ds


def row(wid, split, label, clip="2018-03-07.16-50-00.16-55-00.school.G330", act=1, s=0, e=29):
    return {
        "window_id": wid,
        "clip_id": clip,
        "act_id": str(act),
        "actor_id": "7",
        "start_frame": s,
        "end_frame": e,
        "label": label,
        "split": split,
    }


def rec(sid, split, frames, boxes, span):
    return {
        "sample_id": sid,
        "split": split,
        "label": "pick_up",
        "frames": frames,
        "person_boxes": boxes,
        "object_candidates": [[] for _ in frames],
        "activity_span": span,
    }


def test_load_split_reads_all_three(tmp_path):
    cols = ["window_id", "clip_id", "act_id", "actor_id", "start_frame", "end_frame", "label"]
    for i, s in enumerate(ds.SPLITS):
        with open(tmp_path / f"{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow({k: v for k, v in row(f"w{i}", s, "carry").items() if k in cols})
    rows = ds.load_split(tmp_path)
    assert [r["split"] for r in rows] == list(ds.SPLITS)
    assert rows[0]["start_frame"] == 0 and isinstance(rows[0]["end_frame"], int)


def test_class_table_counts_and_imbalance():
    rows = [row(f"a{i}", "train", "pick_up", act=i) for i in range(6)]
    rows += [row(f"b{i}", "train", "transfer", act=10 + i) for i in range(2)]
    rows += [row("c0", "val", "pick_up", clip="2018-03-11.10-00-00.10-05-00.school.G421", act=20)]
    t = ds.class_table(rows)
    assert t["n_rows"] == {"train": 8, "val": 1, "test": 0}
    assert t["classes"]["pick_up"]["train"] == 6
    assert t["classes"]["pick_up"]["pct_train"] == pytest.approx(75.0)
    assert t["imbalance_ratio"]["train"] == pytest.approx(3.0)
    assert t["n_groups"]["train"] == 1


def test_durations_use_inclusive_frame_span():
    d = ds.durations([row("a", "train", "carry", s=0, e=29)], fps=30)
    assert d["train"]["carry"]["median"] == pytest.approx(1.0)
    assert d["test"]["carry"] == {"n": 0}


def test_window_coverage_padding_and_boxes():
    frames = list(range(0, 99, 3))  # 33 points, 3.2 s at 30 fps
    boxes = [[0, 0, 10, 40] if 30 <= f <= 60 else None for f in frames]
    cov = ds.window_coverage(rec("a", "train", frames, boxes, [30, 60]), 30, points=32, fps=10)
    assert cov["n_frames"] == 33
    assert cov["n_boxed"] == cov["boxed_in_activity"] == 11
    assert cov["boxed_outside_activity"] == 0
    assert cov["pad_before_s"] == pytest.approx(1.0)
    assert cov["truncated_start"] is True
    assert cov["model_window_boxed_points"] == 11
    assert cov["model_window_starts_before_video"] is True


def test_overlapping_pairs_same_actor_only():
    spans = [
        ("a", ("c", 7), 0, 50, "carry"),
        ("b", ("c", 7), 40, 60, "put_down"),
        ("c", ("c", 8), 40, 60, "put_down"),
        ("d", ("c", 7), 61, 90, "carry"),
    ]
    assert ds.overlapping_pairs(spans) == [("a", "b", 11)]


def test_same_person_overlaps_uses_boxes_not_ids():
    a = {**row("w1", "train", "carry", act=1, s=0, e=30), "actor_id": "1"}
    b = {**row("w2", "train", "pick_up", act=2, s=10, e=20), "actor_id": "2"}
    c = {**row("w3", "train", "pick_up", act=3, s=10, e=20), "actor_id": "3"}
    box, far = [0, 0, 10, 40], [100, 0, 110, 40]
    per_track = {
        1: {f: box for f in range(0, 31)},
        2: {f: box for f in range(10, 21)},
        3: {f: far for f in range(10, 21)},
    }
    out = ds.same_person_overlaps([a, b, c], per_track, iou_thr=0.5)
    assert [(o["a"], o["b"], o["labels"]) for o in out] == [("w1", "w2", ("carry", "pick_up"))]


def test_box_stats_and_invalid_boxes():
    r = rec("a", "train", [0, 3, 6], [[0, 0, 10, 100], [5, 5, 3, 50], None], [0, 6])
    b = ds.box_stats(r, frame_size=(100, 200))
    assert b["n_boxes"] == 1 and b["n_invalid"] == 1
    assert b["height_px"] == 100 and b["rel_area"] == pytest.approx(1000 / 20000)


def test_scene_context_counts_people_objects_overlap():
    r = rec("a", "train", [0], [[0, 0, 10, 40]], [0, 0])
    per_frame = {0: [(7, [0, 0, 10, 40]), (8, [2, 0, 12, 40]), (9, [15, 0, 20, 5])]}
    types = {7: "Person", 8: "Person", 9: "Bag"}
    c = ds.scene_context(r, 7, per_frame, types, occlusion_iou=0.3, near_object_px=10)
    assert c["max_persons"] == 2
    assert c["possible_occlusion"] is True
    assert c["frames_near_object"] == 1


def test_integrity_flags_leakage_golden_and_manifest_gaps():
    rows = [
        row("w1", "train", "carry", act=1),
        row("w2", "test", "carry", act=2),  # same clip in two splits
        row("w3", "test", "carry", clip="2018-03-11.10-00-00.10-05-00.school.G421", act=1),
    ]
    recs = [rec("w1", "train", [0], [[0, 0, -1, 5]], [0, 0]), rec("w9", "val", [0], [None], [0, 0])]
    out = ds.integrity(rows, recs, golden={"2018-03-11.10-00-00.10-05-00.school.G421"})
    assert out["clips_in_several_splits"] == 1
    assert out["golden_rows_by_split"] == {"test": 1}
    assert out["rows_missing_from_manifest"] == 2
    assert out["manifest_ids_not_in_split"] == 1
    assert out["records_with_invalid_box"] == 1


def test_pick_examples_is_seeded_and_marked_unverified():
    table = [
        {"sample_id": f"w{i}", "label": "carry", "split": "train", "height_px": float(i + 1)}
        for i in range(30)
    ]
    a = ds.pick_examples(table, per_class=3, seed=1)
    assert a == ds.pick_examples(table, per_class=3, seed=1)
    assert [p["reason"] for p in a] == ["size_small", "size_medium", "size_large"]
    assert all(p["auto_selected"] and not p["manually_verified"] for p in a)


def test_read_activities_keeps_all_actors(tmp_path):
    p = tmp_path / "x.activities.yml"
    p.write_text(
        "- meta: x\n"
        "- act: {act2: {person_transfers_object: 1.0}, id2: 4, timespan: [{tsr0: [10, 40]}],"
        " actors: [{id1: 3}, {id1: 5}]}\n"
    )
    assert ds.read_activities(p) == [
        {
            "act_id": 4,
            "name": "person_transfers_object",
            "actors": [3, 5],
            "start_frame": 10,
            "end_frame": 40,
        }
    ]


def test_index_kpf_finds_kinds_and_duplicates(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    for kind in ("geom", "types", "activities"):
        (tmp_path / "a" / f"c1.{kind}.yml").write_text("")
    (tmp_path / "b" / "c1.activities.yml").write_text("")
    idx = ds.index_kpf(tmp_path)
    assert set(idx["c1"]) == {"activities", "geom", "types"}
    assert len(idx["_duplicates"]["c1"]) == 1


def test_p2_scripts_load_by_path():
    assert "person_picks_up_object" in ds.load_p2_script("make_split").CLASSES
    assert callable(ds.load_p2_script("build_manifest").read_geom)


def test_pilot_subset_is_seeded_stratified_and_never_test():
    recs = [
        {"sample_id": f"{s}{lab}{i}", "split": s, "label": lab}
        for s in ("train", "val", "test")
        for lab in ("carry", "transfer")
        for i in range(10)
    ]
    a = ds.pilot_subset(recs, {"train": 3, "val": 1}, seed=0)
    assert a == ds.pilot_subset(recs, {"train": 3, "val": 1}, seed=0)
    counts = {(r["split"], r["label"]): 0 for r in a}
    for r in a:
        counts[(r["split"], r["label"])] += 1
    assert counts == {
        ("train", "carry"): 3,
        ("train", "transfer"): 3,
        ("val", "carry"): 1,
        ("val", "transfer"): 1,
    }
    with pytest.raises(ValueError):
        ds.pilot_subset(recs, {"test": 1}, seed=0)


def _kpf_tree(root, clip, acts):
    d = root / "annotation" / "sub" / "2018-03-07" / "16"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{clip}.activities.yml").write_text(
        "".join(
            f"- {{act: {{act2: {{{n}: 1}}, id2: {a}, timespan: [{{tsr0: [{s}, {e}]}}], "
            f"actors: [{{id1: 7}}]}}}}\n"
            for a, n, s, e in acts
        )
    )
    (d / f"{clip}.geom.yml").write_text("- {meta: x}\n")
    (d / f"{clip}.types.yml").write_text("- {meta: x}\n")
    return root / "annotation"


def test_annotation_match_and_copy(tmp_path):
    ms = ds.load_p2_script("make_split")
    clip = "2018-03-07.16-50-00.16-55-00.school.G330"
    src = _kpf_tree(tmp_path / "src", clip, [(1, "person_picks_up_object", 0, 29)])
    _kpf_tree(tmp_path / "src", "other.clip", [(1, "person_sits_down", 0, 9)])
    dst = tmp_path / "drive" / "annotation"
    assert ds.copy_clip_annotations(src, dst, {clip}) == {"copied": 3, "skipped": 0}
    assert ds.copy_clip_annotations(src, dst, {clip}) == {"copied": 0, "skipped": 3}
    assert set(ds.index_kpf(dst)) == {clip, "_duplicates"}
    kpf = ds.index_kpf(dst)
    ok = ds.annotation_match([row("w1", "train", "pick_up")], kpf, ms.read_activities)
    assert ok["rows_missing_from_annotations"] == 0
    assert ok["annotation_rows_missing_from_split"] == 0
    bad = ds.annotation_match([row("w1", "train", "pick_up", e=30)], kpf, ms.read_activities)
    assert bad["rows_missing_from_annotations"] == 1
    assert bad["annotation_rows_missing_from_split"] == 1


def test_window_options_expose_the_length_cue_of_each_scheme():
    def rows(n_short, n_long):  # short class: 3 grid points (0.2 s), long class: 40 (3.9 s)
        return [{"label": "short", "start_frame": 0, "end_frame": 6}] * n_short + [
            {"label": "long", "start_frame": 0, "end_frame": 117}
        ] * n_long

    o = ds.window_options(rows(10, 10), rows(5, 5), source_fps=30, fps=10, sizes=(2, 32))
    assert o["centred-32"]["length_cue_val_f1"] == 1.0  # posed count 3 vs 32 gives the class away
    assert o["centred-2"]["length_cue_val_f1"] < 0.5  # both full: no cue
    assert o["resample-2"]["length_cue_val_f1"] == 1.0  # resampling keeps it, as tempo
    assert o["resample-2"]["tempo_factor"] == {"long": 20.0, "short": 1.5}
    assert o["crop-32"]["kept_share"] == {"long": 1.0, "short": 0.0}
    assert o["centred-32"]["full_share"] == {"long": 1.0, "short": 0.0}
