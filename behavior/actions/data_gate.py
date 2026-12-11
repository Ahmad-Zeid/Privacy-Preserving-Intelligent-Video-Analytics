"""Real-data validation gate for dataset v2 (P1 audit, docs/results/p1-audit-2026-12-08.md §3).

Every check runs on the real MEVA annotations, manifest and pose files; none uses synthetic data.
Logic only; the driver is notebooks/team2/hz-data-v2.ipynb, thresholds are in
configs/actions/data_gate.yaml. No check reads test poses or scores anything on test.

  G1 actor_types      every v2 row's actor is a `person` track, except rows whose activity lists
                      no person at all (2, MEVA annotation errors; annotation_audit on split v2)
  G2 split            split_v2.verify: P1's independent rebuild equals P2's committed v2 exactly,
                      and only actor_id differs from v1
  G3 manifest         the manifest has the v2 windows, labels and splits and none of the no-person
                      rows; person_boxes are the actor's own boxes; every object candidate is the
                      box of a non-person track (any capitalisation) in that frame; the actor's
                      box among its object candidates is an error unless an object track in the
                      raw annotations has exactly that box (then listed as a MEVA artefact); every
                      split row missing from the manifest is accounted for
  G4 pose_identity    pose_migrate.verify: one file per row, extraction inputs equal to the row
  G5 pose_quality     keypoint confidence per class and split, against the v1 person-box levels
  G6 person_crops     automatic: confident joints per frame, joints inside the box, box shape;
                      manual: blurred crops looked at in the notebook (never saved or exported)
  shortcuts           count-only and fill-pattern rule macro-F1 (thinning.pattern_screen without
                      thinning) on v1 and v2 poses, per window length, before any training
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from behavior.actions.annotation_audit import PERSON, audit

JOINTS = 17


# ---------------------------------------------------------------- G1, G3: annotations and manifest


def g1_actor_types(v2_rows: list[dict], ann_dir: str | Path) -> dict:
    """Every actor is a person, except rows whose activity has no person actor (listed; the
    manifest must skip them, G3)."""
    rep = audit(ann_dir, v2_rows)
    not_person = sum(v["not_person"] for v in rep["kept_actor_not_person_by_split"].values())
    return {
        "ok": not_person == len(rep["rows_without_person_actor"])
        and rep["rows_actor_changed"] == 0
        and not rep["missing_annotation_files"],
        "actor_not_person": not_person,
        "actor_differs_from_first_person": rep["rows_actor_changed"],
        "rows_without_person_actor": rep["rows_without_person_actor"],
        "missing_annotation_files": rep["missing_annotation_files"][:20],
        "kept_actor_type_by_class": rep["kept_actor_type_by_class"],
    }


def _read_geom_types(geom_path: Path, types_path: Path):
    """per_track[id][frame] = box and id -> lower-case type, with P2's own readers' regexes."""
    import re

    re_id1, re_ts0 = re.compile(r"'?id1'?: (\d+)"), re.compile(r"'?ts0'?: (\d+)")
    re_g0 = re.compile(r"'?g0'?: '?(\d+) (\d+) (\d+) (\d+)")
    re_type = re.compile(r"'?cset3'?: \{\s*'?([A-Za-z_]+)'?")
    per_track: dict[int, dict[int, list[int]]] = defaultdict(dict)
    for line in open(geom_path):
        a, t, g = re_id1.search(line), re_ts0.search(line), re_g0.search(line)
        if a and t and g:
            per_track[int(a.group(1))][int(t.group(1))] = [int(v) for v in g.groups()]
    types = {}
    for line in open(types_path):
        a, t = re_id1.search(line), re_type.search(line)
        if a and t:
            types[int(a.group(1))] = t.group(1).lower()
    return per_track, types


def _manifest_window_frames():
    """P2's own window rule (data/scripts/build_manifest.py), loaded from the script itself."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "data" / "scripts" / "build_manifest.py"
    spec = importlib.util.spec_from_file_location("_build_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.window_frames


def g3_manifest(
    manifest_rows: list[dict],
    v2_rows: list[dict],
    ann_dir: str | Path | None,
    excluded: list[str] | tuple = (),
) -> dict:
    """Manifest vs split v2 and vs the annotations (`ann_dir` None: annotation part skipped).
    `excluded`: window ids that must not be in the manifest (no person actor, G1).

    The actor's own box among a window's object candidates is an implementation error (zero
    tolerance) unless, in that frame, a non-person track in the raw geom.yml has exactly that box:
    then it is a MEVA annotation artefact, listed with the object tracks. Without annotations the
    two cannot be told apart and every such window fails. Split rows missing from the manifest
    must be either `excluded` or rows with fewer than 2 actor boxes in the raw geometry over
    build_manifest's own window frames (its `skipped_too_few_person_boxes`)."""
    split = {r["window_id"]: r for r in v2_rows}
    man = {r["sample_id"]: r for r in manifest_rows}
    wrong_meta = [
        s
        for s, r in man.items()
        if s not in split
        or r["label"] != split[s]["label"]
        or r["split"] != split[s]["split"]
        or r.get("activity_span") != [int(split[s]["start_frame"]), int(split[s]["end_frame"])]
    ]
    own_box = {  # window -> frames where the actor's own box is among the object candidates
        r["sample_id"]: [
            f
            for f, b, c in zip(r["frames"], r["person_boxes"], r["object_candidates"], strict=True)
            if b is not None and b in c
        ]
        for r in manifest_rows
    }
    own_box = {s: fs for s, fs in own_box.items() if fs}
    missing = sorted(set(split) - set(man))
    out = {
        "manifest_rows": len(man),
        "split_rows": len(split),
        "split_rows_not_in_manifest": len(missing),
        "split_rows_not_in_manifest_ids": missing,
        "rows_not_matching_split": len(wrong_meta),
        "examples_not_matching": wrong_meta[:10],
        "windows_with_own_box_among_objects": len(own_box),
        "excluded_rows_in_manifest": sorted(set(excluded) & set(man)),
    }
    ok = not wrong_meta and not out["excluded_rows_in_manifest"]
    if ann_dir is None:
        out["pose_inputs_ok"] = False  # person boxes cannot be checked without annotations
        out["ok"] = False
        return out
    window_frames = _manifest_window_frames()
    files = {p.name: p for p in Path(ann_dir).rglob("*.yml")}
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in manifest_rows:
        by_clip[r.get("clip_id") or Path(r["video"]).name.split(".r13")[0]].append(r)
    unexplained = [s for s in missing if s not in set(excluded)]
    for s in unexplained:
        by_clip.setdefault(split[s]["clip_id"], [])
    person_cands = actor_box_wrong = checked = same_box = 0
    no_files, own_errors, artefacts, too_few = [], [], [], []
    for clip, rs in by_clip.items():
        g, t = files.get(f"{clip}.geom.yml"), files.get(f"{clip}.types.yml")
        if g is None or t is None:
            no_files.append(clip)
            continue
        per_track, types = _read_geom_types(g, t)
        object_boxes_at: dict[int, list] = defaultdict(list)
        object_tracks_at: dict[int, list] = defaultdict(list)
        person_boxes_at: dict[int, list] = defaultdict(list)
        for tid, fr in per_track.items():
            is_person = types.get(tid) == PERSON
            for f, b in fr.items():
                (person_boxes_at if is_person else object_boxes_at)[f].append(b)
                if not is_person:
                    object_tracks_at[f].append((tid, b))
        last_frame = max((f for fr in per_track.values() for f in fr), default=0)
        for s in unexplained:
            sr = split[s]
            if sr["clip_id"] != clip:
                continue
            actor = per_track.get(int(sr["actor_id"]), {}) if sr["actor_id"] else {}
            frames = window_frames(int(sr["start_frame"]), int(sr["end_frame"]), last_frame)
            n_boxes = sum(f in actor for f in frames)
            if n_boxes < 2:
                too_few.append(
                    {
                        "window": s,
                        "clip": clip,
                        "actor": sr["actor_id"],
                        "label": sr["label"],
                        "split": sr["split"],
                        "window_frames": len(frames),
                        "actor_boxes": n_boxes,
                    }
                )
        for r in rs:
            checked += 1
            actor = per_track.get(int(split[r["sample_id"]]["actor_id"]), {})
            if any(b != actor.get(f) for f, b in zip(r["frames"], r["person_boxes"], strict=True)):
                actor_box_wrong += 1
            for f, c in zip(r["frames"], r["object_candidates"], strict=True):
                for b in c:
                    if b not in object_boxes_at.get(f, []):
                        person_cands += 1  # only a person track has this box here
                    elif b in person_boxes_at.get(f, []):
                        same_box += 1  # an object annotated with exactly a person's box
            fs = own_box.get(r["sample_id"])
            if fs:
                tracks = {
                    f: [tid for tid, b in object_tracks_at.get(f, []) if b == actor.get(f)]
                    for f in fs
                }
                if not all(tracks.values()):
                    own_errors.append(r["sample_id"])
                else:
                    ids = sorted({tid for ts in tracks.values() for tid in ts})
                    artefacts.append(
                        {
                            "window": r["sample_id"],
                            "clip": clip,
                            "label": r["label"],
                            "split": r["split"],
                            "actor": int(split[r["sample_id"]]["actor_id"]),
                            "frames": fs,
                            "of_frames": len(r["frames"]),
                            "object_tracks": [[tid, types.get(tid)] for tid in ids],
                        }
                    )
    unexplained_missing = sorted(set(unexplained) - {x["window"] for x in too_few})
    out.update(
        {
            "rows_checked_against_geom": checked,
            "clips_without_geom": len(no_files),
            "rows_person_boxes_not_the_actor": actor_box_wrong,
            "object_candidates_not_from_an_object_track": person_cands,
            "object_tracks_with_a_persons_exact_box": same_box,  # MEVA data, reported only
            # zero tolerance: the actor's box among its object candidates with no object track
            # holding exactly that box in that frame (a manifest-building error)
            "actor_box_as_object_errors": own_errors,
            # reported only: an object track in the raw annotations has exactly the actor's box
            "actor_box_coincides_with_object_track": artefacts,
            "split_rows_skipped_too_few_actor_boxes": too_few,
            "split_rows_missing_unexplained": unexplained_missing,
        }
    )
    # What pose extraction reads (video, frames, the actor's boxes, label, split, span): checked
    # before any pose is migrated or extracted. Object candidates are only carried into the pose
    # files; their checks are part of `ok`, which the training gate requires.
    out["pose_inputs_ok"] = ok and actor_box_wrong == 0 and not no_files and not unexplained_missing
    out["ok"] = out["pose_inputs_ok"] and person_cands == 0 and not own_errors
    return out


# ---------------------------------------------------------------- G5, G6: pose files


def window_pose_stats(z, min_conf: float, margin: float) -> dict | None:
    """Per window (an opened .npz): over frames that have a pose, mean keypoint score, confident
    joints per frame, share of confident joints inside the person box (+ margin), box h/w."""
    k, b = np.asarray(z["kpts"], float), np.asarray(z["person_boxes"], float)
    posed = np.isfinite(k[:, :, 2]).all(1) & np.isfinite(b).all(1)
    if not posed.any():
        return None
    k, b = k[posed], b[posed]
    conf = k[:, :, 2]
    good = conf >= min_conf
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    mx, my = (margin * w)[:, None], (margin * h)[:, None]
    inside = (
        (k[:, :, 0] >= b[:, 0:1] - mx)
        & (k[:, :, 0] <= b[:, 2:3] + mx)
        & (k[:, :, 1] >= b[:, 1:2] - my)
        & (k[:, :, 1] <= b[:, 3:4] + my)
    )
    return {
        "posed_frames": int(posed.sum()),
        "mean_conf": float(conf.mean()),
        "confident_joints": float(good.sum(1).mean()),
        "in_box": float(inside[good].mean()) if good.any() else float("nan"),
        "box_h_over_w": float(np.median(h / np.maximum(w, 1e-6))),
    }


def pose_report(pose_dir: str | Path, splits=("train", "val"), min_conf=0.3, margin=0.1) -> dict:
    """window_pose_stats for every .npz of `splits`: {sample_id: stats + label, split}."""
    out = {}
    for p in sorted(Path(pose_dir).glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if str(z["split"]) not in splits:
                continue
            s = window_pose_stats(z, min_conf, margin)
            out[p.stem] = {
                **(s or {"posed_frames": 0}),
                "label": str(z["label"]),
                "split": str(z["split"]),
            }
    return out


def _q(v) -> dict:
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {
        "n": len(v),
        "p10": round(float(np.percentile(v, 10)), 3),
        "p50": round(float(np.median(v)), 3),
    }


def g5_g6(report: dict, th: dict, groups: dict[str, set[str]] | None = None) -> dict:
    """Per split x class (and per extra `groups` of sample ids, e.g. actor changed / unchanged):
    distributions and the pass/fail rules of configs/actions/data_gate.yaml `thresholds`.

    The median rules gate every split x class. The low-score tail rule (share of windows whose
    mean keypoint score is below `low_conf`) gates the cells of `th["low_conf_share_gates"]` (a
    group name) when that group is given; every other cell's tail is reported, never dropped
    (amendment 2026-12-10, docs/results/p1-audit-2026-12-08.md, G5)."""
    cells: dict[str, list[dict]] = defaultdict(list)
    for sid, s in report.items():
        cells[f"{s['split']}/{s['label']}"].append(s)
        for g, ids in (groups or {}).items():
            if sid in ids:
                cells[f"{s['split']}/{s['label']}/{g}"].append(s)
    tail_group = th.get("low_conf_share_gates")
    tail_group = tail_group if tail_group in (groups or {}) else None
    table, fails, reported = {}, [], []
    for key, ss in sorted(cells.items()):
        posed = [s for s in ss if s["posed_frames"] > 0]
        low = sum(s["mean_conf"] < th["low_conf"] for s in posed)
        row = {
            "windows": len(ss),
            "no_pose": len(ss) - len(posed),
            "mean_conf": _q([s["mean_conf"] for s in posed]),
            "low_conf_windows": int(low),
            "low_conf_share": round(low / len(posed), 4) if posed else 1.0,
            "confident_joints": _q([s["confident_joints"] for s in posed]),
            "in_box": _q([s["in_box"] for s in posed]),
            "box_h_over_w": _q([s["box_h_over_w"] for s in posed]),
        }
        table[key] = row
        tail = f"G5 {key}: {row['low_conf_share']:.1%} windows below {th['low_conf']}"
        tail_over = row["low_conf_share"] > th["max_low_conf_share"]
        if key.count("/") == 2:  # a group cell: only the tail rule, only for the gating group
            if tail_over:
                (fails if key.endswith("/" + str(tail_group)) else reported).append(tail)
            continue
        if row["mean_conf"].get("p50", 0) < th["min_class_median_conf"]:
            fails.append(f"G5 {key}: median mean-conf {row['mean_conf'].get('p50')}")
        if tail_over:
            (reported if tail_group else fails).append(tail)
        if row["confident_joints"].get("p50", 0) < th["min_class_median_confident_joints"]:
            fails.append(f"G6 {key}: median confident joints {row['confident_joints'].get('p50')}")
        if row["in_box"].get("p50", 0) < th["min_class_median_in_box"]:
            fails.append(f"G6 {key}: median in-box share {row['in_box'].get('p50')}")
    return {"ok": not fails, "fails": fails, "reported": reported, "table": table}


# ---------------------------------------------------------------- shortcuts


def shortcut_baselines(pose_dir, base_cfg: dict, frames_list, seed: int = 0) -> dict:
    """Count-only / fill-pattern rule macro-F1 on val (train-fitted), per window length."""
    from behavior.actions.dataset import PoseClips
    from behavior.actions.thinning import pattern_screen
    from behavior.actions.window_study import study_config

    classes = base_cfg["classes"]
    out = {}
    for frames in frames_list:
        dc = study_config(base_cfg, frames)["data"]
        tr = PoseClips(pose_dir, "train", classes, dc, train=True)
        va = PoseClips(pose_dir, "val", classes, dc)
        r = pattern_screen(
            [w for _, w in tr.eval_windows],
            tr.labels,
            [w for _, w in va.eval_windows],
            va.labels,
            classes,
            None,
            seed,
        )
        out[f"W{frames}"] = {
            "train": len(tr.labels),
            "val": len(va.labels),
            "rule_macro_f1": r["none"]["rule_macro_f1"],
            "per_class": r["none"]["per_class"],
        }
    return out


# ---------------------------------------------------------------- dataset statistics (manifest)


def manifest_stats(
    rows: list[dict], splits=("train", "val"), source_fps=30.0, points=32, fps=10.0
) -> dict:
    """Per split x class, from the manifest alone: windows, boxed points of the centred model
    window (`points` at `fps`), boxed frames outside the activity, actor height, and the share of
    frames with at least one object candidate. Plus plug-in rules (val macro-F1 of 'most frequent
    train label per key'): boxed-point count (the count-only shortcut before any pose), object
    presence (share of frames with a GT object candidate, in quarters: a shortcut for the Pose +
    Object model, since MEVA boxes objects mostly during activities), and both together."""
    from behavior.actions.data_stats import box_stats, window_coverage
    from behavior.actions.thinning import rule_f1

    cells: dict[str, list[tuple]] = defaultdict(list)
    keys: dict[str, list] = defaultdict(list)
    labels: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["split"] not in splits:
            continue
        c, b = window_coverage(r, source_fps, points, fps), box_stats(r)
        with_obj = np.mean([len(x) > 0 for x in r["object_candidates"]])
        cells[f"{r['split']}/{r['label']}"].append(
            (
                c["model_window_boxed_points"],
                c["boxed_outside_activity"],
                b.get("height_px", np.nan),
                with_obj,
            )
        )
        keys[r["split"]].append((c["model_window_boxed_points"], int(round(4 * with_obj))))
        labels[r["split"]].append(r["label"])
    table = {}
    for k, v in sorted(cells.items()):
        a = np.asarray(v, float)
        table[k] = {
            "windows": len(v),
            "window_boxed_points_p50": float(np.median(a[:, 0])),
            "boxed_outside_activity_p50": float(np.median(a[:, 1])),
            "height_px_p50": float(np.nanmedian(a[:, 2])),
            "object_candidate_frame_share": round(float(a[:, 3].mean()), 3),
        }
    out = {"table": table}
    if labels.get("train") and labels.get("val"):
        classes = sorted(set(labels["train"]))
        idx = {c: i for i, c in enumerate(classes)}
        ok = [i for i, y in enumerate(labels["val"]) if y in idx]
        ytr = [idx[y] for y in labels["train"]]
        yva = [idx[labels["val"][i]] for i in ok]
        for name, part in (
            ("box_count", lambda k: k[0]),
            ("object_presence", lambda k: k[1]),
            ("box_count_and_object_presence", lambda k: k),
        ):
            out[f"{name}_rule_macro_f1"] = round(
                rule_f1(
                    [part(k) for k in keys["train"]],
                    ytr,
                    [part(keys["val"][i]) for i in ok],
                    yva,
                    len(classes),
                ),
                4,
            )
    return out


def approved_gate(gate_root: str | Path) -> dict:
    """The latest gate run's verdict under `gate_root` (results/data-v2/<run>/gate.json); raises
    unless it is approved for training (automatic checks passed and the visual check signed off)."""
    import json

    runs = sorted(p for p in Path(gate_root).glob("*/gate.json"))
    if not runs:
        raise RuntimeError(f"no gate run under {gate_root}: run hz-data-v2.ipynb first")
    g = json.loads(runs[-1].read_text())
    v = g.get("verdict", {})
    if not v.get("approved_for_training"):
        raise RuntimeError(f"dataset v2 gate not approved ({runs[-1]}): {v}")
    return {"gate": str(runs[-1]), "code": g.get("code"), "verdict": v}
