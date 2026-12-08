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
                      box of a non-person track (any capitalisation) in that frame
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


def g3_manifest(
    manifest_rows: list[dict],
    v2_rows: list[dict],
    ann_dir: str | Path | None,
    excluded: list[str] | tuple = (),
) -> dict:
    """Manifest vs split v2 and vs the annotations (`ann_dir` None: annotation part skipped).
    `excluded`: window ids that must not be in the manifest (no person actor, G1)."""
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
    own_box_as_object = sum(
        any(
            b is not None and b in c
            for b, c in zip(r["person_boxes"], r["object_candidates"], strict=True)
        )
        for r in manifest_rows
    )
    out = {
        "manifest_rows": len(man),
        "split_rows": len(split),
        "split_rows_not_in_manifest": len(set(split) - set(man)),
        "rows_not_matching_split": len(wrong_meta),
        "examples_not_matching": wrong_meta[:10],
        "windows_with_own_box_among_objects": own_box_as_object,
        "excluded_rows_in_manifest": sorted(set(excluded) & set(man)),
    }
    ok = not wrong_meta and own_box_as_object == 0 and not out["excluded_rows_in_manifest"]
    if ann_dir is not None:
        files = {p.name: p for p in Path(ann_dir).rglob("*.yml")}
        by_clip: dict[str, list[dict]] = defaultdict(list)
        for r in manifest_rows:
            by_clip[r.get("clip_id") or Path(r["video"]).name.split(".r13")[0]].append(r)
        person_cands = actor_box_wrong = checked = same_box = 0
        no_files = []
        for clip, rs in by_clip.items():
            g, t = files.get(f"{clip}.geom.yml"), files.get(f"{clip}.types.yml")
            if g is None or t is None:
                no_files.append(clip)
                continue
            per_track, types = _read_geom_types(g, t)
            object_boxes_at: dict[int, list] = defaultdict(list)
            person_boxes_at: dict[int, list] = defaultdict(list)
            for tid, fr in per_track.items():
                at = person_boxes_at if types.get(tid) == PERSON else object_boxes_at
                for f, b in fr.items():
                    at[f].append(b)
            for r in rs:
                checked += 1
                actor = per_track.get(int(split[r["sample_id"]]["actor_id"]), {})
                if any(
                    b != actor.get(f) for f, b in zip(r["frames"], r["person_boxes"], strict=True)
                ):
                    actor_box_wrong += 1
                for f, c in zip(r["frames"], r["object_candidates"], strict=True):
                    for b in c:
                        if b not in object_boxes_at.get(f, []):
                            person_cands += 1  # only a person track has this box here
                        elif b in person_boxes_at.get(f, []):
                            same_box += 1  # an object annotated with exactly a person's box
        out.update(
            {
                "rows_checked_against_geom": checked,
                "clips_without_geom": len(no_files),
                "rows_person_boxes_not_the_actor": actor_box_wrong,
                "object_candidates_not_from_an_object_track": person_cands,
                "object_tracks_with_a_persons_exact_box": same_box,  # MEVA data, reported only
            }
        )
        ok = ok and actor_box_wrong == 0 and person_cands == 0 and not no_files
    out["ok"] = ok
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
    distributions and the pass/fail rules of configs/actions/data_gate.yaml `thresholds`."""
    cells: dict[str, list[dict]] = defaultdict(list)
    for sid, s in report.items():
        cells[f"{s['split']}/{s['label']}"].append(s)
        for g, ids in (groups or {}).items():
            if sid in ids:
                cells[f"{s['split']}/{s['label']}/{g}"].append(s)
    table, fails = {}, []
    for key, ss in sorted(cells.items()):
        posed = [s for s in ss if s["posed_frames"] > 0]
        row = {
            "windows": len(ss),
            "no_pose": len(ss) - len(posed),
            "mean_conf": _q([s["mean_conf"] for s in posed]),
            "low_conf_share": round(
                float(np.mean([s["mean_conf"] < th["low_conf"] for s in posed])) if posed else 1.0,
                4,
            ),
            "confident_joints": _q([s["confident_joints"] for s in posed]),
            "in_box": _q([s["in_box"] for s in posed]),
            "box_h_over_w": _q([s["box_h_over_w"] for s in posed]),
        }
        table[key] = row
        if key.count("/") == 1:  # pass/fail on split x class only
            if row["mean_conf"].get("p50", 0) < th["min_class_median_conf"]:
                fails.append(f"G5 {key}: median mean-conf {row['mean_conf'].get('p50')}")
            if row["low_conf_share"] > th["max_low_conf_share"]:
                fails.append(
                    f"G5 {key}: {row['low_conf_share']:.1%} windows below {th['low_conf']}"
                )
            if row["confident_joints"].get("p50", 0) < th["min_class_median_confident_joints"]:
                fails.append(
                    f"G6 {key}: median confident joints {row['confident_joints'].get('p50')}"
                )
            if row["in_box"].get("p50", 0) < th["min_class_median_in_box"]:
                fails.append(f"G6 {key}: median in-box share {row['in_box'].get('p50')}")
    return {"ok": not fails, "fails": fails, "table": table}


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
