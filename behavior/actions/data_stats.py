"""Descriptive statistics and integrity checks for Team 2's MEVA action data (P1.0, no training).

Reads, never writes, P2's data:
  - split rows: data/splits/{train,val,test}.csv (one row per kept MEVA activity instance)
  - manifest records: meva_windows_<version>.jsonl from data/scripts/build_manifest.py
  - raw KPF annotations (*.activities.yml, *.geom.yml, *.types.yml) for what the manifest drops:
    all actors of an activity, other people in the frame, other activities of the same actor.

Four units are kept apart on purpose:
  activity instance  one (clip, act_id) of a kept class in the KPF activities file
  split row          one CSV line (P2 writes one per instance, actor = first actor only)
  manifest record    one JSONL line (a split row with boxes; build_manifest.py may skip rows)
  usable sample      a manifest record whose model window has >= `usable_min_boxed_points` boxes

Pure numpy + pyyaml so tests run on CPU without data. Plotting lives in the notebook.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SPLITS = ("train", "val", "test")
REPO = Path(__file__).resolve().parents[2]


# ── loading ──────────────────────────────────────────────────────────────────


def load_p2_script(name: str):
    """Import one of P2's scripts in data/scripts (not a package) by path, to reuse its parsers
    (`build_manifest.read_geom`, `read_types`, `find_one`; `make_split.CLASSES`) without copying."""
    path = REPO / "data" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p2_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_split(splits_dir: str | Path) -> list[dict[str, Any]]:
    """All split rows, with `split` added and frame numbers as ints."""
    rows = []
    for s in SPLITS:
        with open(Path(splits_dir) / f"{s}.csv", newline="") as f:
            for r in csv.DictReader(f):
                r["split"] = s
                r["start_frame"], r["end_frame"] = int(r["start_frame"]), int(r["end_frame"])
                rows.append(r)
    return rows


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_id_list(text: str) -> set[str]:
    """IDs from a text list (one per line, '#' comments ignored), e.g. golden_clips.txt."""
    return {ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")}


def index_kpf(ann_dir: str | Path) -> dict[str, dict[str, Any]]:
    """clip -> {"activities"|"geom"|"types": path} from ONE walk of the annotation tree (a recursive
    glob per clip is slow on a mounted Drive). Clips with two files of one kind are listed under
    "_duplicates" so they can be reported, not silently picked."""
    index: dict[str, dict[str, Any]] = defaultdict(dict)
    dups: dict[str, list[Path]] = defaultdict(list)
    for p in Path(ann_dir).rglob("*.yml"):
        for kind in ("activities", "geom", "types"):
            if p.name.endswith(f".{kind}.yml"):
                clip = p.name[: -len(f".{kind}.yml")]
                if kind in index[clip]:
                    dups[clip].append(p)
                index[clip][kind] = p
    out = dict(index)
    out["_duplicates"] = dict(dups)
    return out


def copy_clip_annotations(src_ann: str | Path, dst_ann: str | Path, clips: set[str]) -> dict:
    """Copy the KPF files of `clips` from a local annotation checkout to `dst_ann` (e.g. on Drive),
    keeping their paths relative to the annotation root. Files already there with the same size are
    skipped, so an interrupted copy can simply be run again."""
    src_ann, dst_ann = Path(src_ann), Path(dst_ann)
    copied = skipped = 0
    for clip, files in index_kpf(src_ann).items():
        if clip == "_duplicates" or clip not in clips:
            continue
        for p in files.values():
            dst = dst_ann / p.relative_to(src_ann)
            if dst.exists() and dst.stat().st_size == p.stat().st_size:
                skipped += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
            copied += 1
    return {"copied": copied, "skipped": skipped}


def annotation_match(rows: list[dict[str, Any]], kpf: dict, read_fn) -> dict:
    """Do the annotations reproduce the split? `read_fn` is P2's make_split.read_activities; every
    split row must come back exactly (clip, act_id, actor_id, start, end, label) and no kept
    activity of a split clip may be missing from the split."""

    def key(clip, d):
        s, e = int(d["start_frame"]), int(d["end_frame"])
        return (clip, str(d["act_id"]), str(d["actor_id"]), s, e, d["label"])

    split = Counter(key(r["clip_id"], r) for r in rows)
    ann: Counter = Counter()
    clips = sorted({r["clip_id"] for r in rows})
    no_file = [c for c in clips if "activities" not in kpf.get(c, {})]
    for c in clips:
        if c not in no_file:
            ann.update(key(c, a) for a in read_fn(str(kpf[c]["activities"])))
    missing, extra = split - ann, ann - split
    return {
        "split_rows": sum(split.values()),
        "rebuilt_rows": sum(ann.values()),
        "clips_without_activities_file": len(no_file),
        "rows_missing_from_annotations": sum(missing.values()),
        "annotation_rows_missing_from_split": sum(extra.values()),
        "examples_missing": [list(k) for k in list(missing)[:3]],
        "examples_extra": [list(k) for k in list(extra)[:3]],
    }


def read_activities(path: str | Path) -> list[dict[str, Any]]:
    """Every activity in a KPF activities.yml: id, MEVA name, ALL actor ids, frame span.
    (make_split.read_activities keeps only the split classes and the first actor.)"""
    docs = yaml.safe_load(Path(path).read_text()) or []
    out = []
    for entry in docs:
        act = entry.get("act") if isinstance(entry, dict) else None
        if not act:
            continue
        names = act.get("act2") or act.get("act3") or {}
        name = next(iter(names), None) if isinstance(names, dict) else names
        start, end = act["timespan"][0]["tsr0"]
        out.append(
            {
                "act_id": act.get("id2"),
                "name": name,
                "actors": [a["id1"] for a in act.get("actors", [])],
                "start_frame": int(start),
                "end_frame": int(end),
            }
        )
    return out


# ── B: classes ───────────────────────────────────────────────────────────────


def class_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per class x split, % of each split, imbalance ratio (largest / smallest class) and the
    number of distinct recordings (clips) and date-hour groups per class and split."""
    classes = sorted({r["label"] for r in rows})
    counts = {s: Counter(r["label"] for r in rows if r["split"] == s) for s in SPLITS}
    total = Counter(r["label"] for r in rows)
    clips = defaultdict(set)
    for r in rows:
        clips[(r["split"], r["label"])].add(r["clip_id"])
    table = {}
    for c in classes:
        table[c] = {"total": total[c], "pct_total": 100 * total[c] / len(rows)}
        for s in SPLITS:
            n_s = sum(counts[s].values())
            table[c][s] = counts[s][c]
            table[c][f"pct_{s}"] = 100 * counts[s][c] / n_s if n_s else 0.0
            table[c][f"share_in_{s}"] = 100 * counts[s][c] / total[c]
            table[c][f"clips_{s}"] = len(clips[(s, c)])
    imbalance = {
        s: max(counts[s].values()) / max(1, min(counts[s][c] for c in classes))
        for s in SPLITS
        if counts[s]
    }
    return {
        "classes": table,
        "n_rows": {s: sum(counts[s].values()) for s in SPLITS},
        "n_clips": {s: len({r["clip_id"] for r in rows if r["split"] == s}) for s in SPLITS},
        "n_groups": {
            s: len({group_of(r["clip_id"]) for r in rows if r["split"] == s}) for s in SPLITS
        },
        "imbalance_ratio": imbalance,
    }


def group_of(clip_id: str) -> str:
    """P2's split group: date + start hour, e.g. 2018-03-07.16."""
    date, start = clip_id.split(".")[:2]
    return f"{date}.{start[:2]}"


# ── C: time ──────────────────────────────────────────────────────────────────


def summarize(values, percentiles=(5, 25, 50, 75, 95)) -> dict[str, float]:
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "min": v.min(), "max": v.max(), "mean": v.mean()}
    out["median"] = np.median(v)
    out.update({f"p{p}": float(np.percentile(v, p)) for p in percentiles})
    return {k: round(float(x), 3) for k, x in out.items()}


def durations(rows: list[dict[str, Any]], fps: float, percentiles=(5, 25, 50, 75, 95)) -> dict:
    """Activity length (seconds, from the annotated span) per split and class."""
    out: dict[str, dict] = {}
    for s in (*SPLITS, "all"):
        sub = [r for r in rows if s == "all" or r["split"] == s]
        out[s] = {
            c: summarize(
                [(r["end_frame"] - r["start_frame"] + 1) / fps for r in sub if r["label"] == c],
                percentiles,
            )
            for c in sorted({r["label"] for r in rows})
        }
    return out


def window_coverage(rec: dict[str, Any], source_fps: float, points: int, fps: float) -> dict:
    """How a manifest record's sampled frames relate to the activity and to a fixed model window.

    The model window (`points` at `fps`, centred on the activity middle) is only a measuring stick
    here; no window design is chosen in P1.0.
    """
    frames = rec["frames"]
    boxes = rec["person_boxes"]
    a0, a1 = rec["activity_span"]
    boxed = [f for f, b in zip(frames, boxes, strict=True) if b is not None]
    inside = [f for f in frames if a0 <= f <= a1]
    mid = (a0 + a1) / 2
    half = (points - 1) / 2 * source_fps / fps
    w0 = mid - half
    step = source_fps / fps
    grid = [w0 + i * step for i in range(points)]
    # a grid point is "boxed" if a boxed manifest frame falls in [g - step/2, g + step/2)
    near = [any(g - step / 2 <= f < g + step / 2 for f in boxed) for g in grid]
    return {
        "n_frames": len(frames),
        "n_boxed": len(boxed),
        "frac_boxed": len(boxed) / len(frames) if frames else 0.0,
        "n_in_activity": len(inside),
        "boxed_in_activity": sum(1 for f in boxed if a0 <= f <= a1),
        "pad_before_s": max(0.0, (a0 - frames[0]) / source_fps) if frames else 0.0,
        "pad_after_s": max(0.0, (frames[-1] - a1) / source_fps) if frames else 0.0,
        "window_s": (frames[-1] - frames[0]) / source_fps if frames else 0.0,
        "truncated_start": bool(frames) and frames[0] == 0,
        "boxed_outside_activity": sum(1 for f in boxed if not a0 <= f <= a1),
        "model_window_boxed_points": int(sum(near)),
        "model_window_starts_before_video": w0 < 0,
    }


def window_options(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    source_fps: float,
    fps: float,
    sizes=(8, 16, 32),
) -> dict[str, dict]:
    """Compare ways of turning an annotated activity into a fixed-size model input, from the split
    spans alone (train and val rows only; MEVA boxes, hence poses, exist only inside the activity).

    n = grid points (at `fps`) inside the activity. Per scheme:
      centred-W     window of W points at native tempo, centred; min(n, W) points posed, rest empty
      resample-T    the n activity points resampled to T: always full, tempo scaled by n / T
      crop-W        native tempo, W points inside the activity; activities with n < W are dropped
    `length_cue_val_f1`: val macro-F1 of a classifier fit on train that sees only the length
    information the scheme leaves in the input (posed count; for resample-T the tempo factor, an
    upper bound since tempo is seen only through motion speed). Chance with 8 classes is 0.125.
    `full_share`: share of inputs with every point posed at native tempo, as continuous Team 1
    tracks give at deployment. `kept_share`, `coverage` (share of the activity seen) and, for
    resample-T, `tempo_factor` (n / T) are per class over train (shares: mean, the rest: median)."""
    from behavior.actions.metrics import count_only_baseline

    step = source_fps / fps

    def n_points(r):
        return int((r["end_frame"] - r["start_frame"]) // step) + 1

    tr = [(n_points(r), r["label"]) for r in train_rows]
    va = [(n_points(r), r["label"]) for r in val_rows]
    classes = sorted({c for _, c in tr})

    def per_class(vals, agg=np.median):
        return {
            c: float(agg([v for v, (_, y) in zip(vals, tr, strict=True) if y == c]))
            for c in classes
        }

    out: dict[str, dict] = {}
    for w in sizes:
        out[f"centred-{w}"] = {
            "length_cue_val_f1": count_only_baseline(
                [min(n, w) for n, _ in tr],
                [y for _, y in tr],
                [min(n, w) for n, _ in va],
                [y for _, y in va],
            ),
            "full_share": per_class([float(n >= w) for n, _ in tr], np.mean),
            "kept_share": {c: 1.0 for c in classes},
            "coverage": per_class([min(n, w) / n for n, _ in tr]),
        }
        out[f"resample-{w}"] = {
            "length_cue_val_f1": count_only_baseline(
                [n for n, _ in tr], [y for _, y in tr], [n for n, _ in va], [y for _, y in va]
            ),
            "full_share": {c: 0.0 for c in classes},  # tempo differs from deployment's 1.0
            "kept_share": {c: 1.0 for c in classes},
            "coverage": {c: 1.0 for c in classes},
            "tempo_factor": per_class([n / w for n, _ in tr]),
        }
        kt = [(n, y) for n, y in tr if n >= w]
        kv = [(n, y) for n, y in va if n >= w]
        out[f"crop-{w}"] = {
            "length_cue_val_f1": count_only_baseline(
                [w] * len(kt), [y for _, y in kt], [w] * len(kv), [y for _, y in kv]
            )
            if kt and kv
            else None,
            "full_share": {c: 1.0 for c in classes},
            "kept_share": per_class([float(n >= w) for n, _ in tr], np.mean),
            "coverage": per_class([min(w / n, 1.0) for n, _ in tr]),
        }
    return out


def overlapping_pairs(
    spans: list[tuple[str, Any, int, int, str]],
) -> list[tuple[str, str, int]]:
    """Pairs of spans of the SAME (clip, actor) that share frames.

    spans: (id, (clip, actor) key, start_frame, end_frame, label). Returns (id_a, id_b, overlap
    frames). Used on activity spans (simultaneous labels) and on padded window spans (overlapping
    windows), which are different questions.
    """
    by_key = defaultdict(list)
    for sid, key, a, b, _ in spans:
        by_key[key].append((a, b, sid))
    out = []
    for items in by_key.values():
        items.sort()
        for i, (_, b, sid) in enumerate(items):
            for a2, b2, sid2 in items[i + 1 :]:
                if a2 > b:
                    break
                out.append((sid, sid2, min(b, b2) - a2 + 1))
    return out


def same_person_overlaps(
    clip_rows: list[dict[str, Any]], per_track: dict[int, dict[int, list]], iou_thr: float
) -> list[dict[str, Any]]:
    """Time-overlapping rows of ONE clip whose actor boxes coincide (median IoU >= iou_thr over the
    shared frames): probably the same person with two labels at once.

    Needed because in the split every row has its own actor id (MEVA actor tracks are per
    activity), so overlaps cannot be found by id. per_track: build_manifest.read_geom()[0].
    """
    out = []
    rs = sorted(clip_rows, key=lambda r: r["start_frame"])
    for i, a in enumerate(rs):
        ta = per_track.get(int(a["actor_id"]), {})
        for b in rs[i + 1 :]:
            if b["start_frame"] > a["end_frame"]:
                break
            tb = per_track.get(int(b["actor_id"]), {})
            shared = sorted(set(ta) & set(tb))
            if not shared:
                continue
            m = float(np.median([iou(ta[f], tb[f]) for f in shared]))
            if m >= iou_thr:
                out.append(
                    {
                        "a": a["window_id"],
                        "b": b["window_id"],
                        "labels": tuple(sorted((a["label"], b["label"]))),
                        "shared_frames": len(shared),
                        "median_iou": round(m, 3),
                        "split_a": a["split"],
                        "split_b": b["split"],
                    }
                )
    return out


# ── D: person size ───────────────────────────────────────────────────────────


def box_ok(b) -> bool:
    return b is not None and len(b) == 4 and b[2] > b[0] and b[3] > b[1] and min(b) >= 0


def box_stats(rec: dict[str, Any], frame_size: tuple[int, int] | None = None) -> dict:
    """Actor box size over a record's frames, in original pixels. frame_size = (width, height)."""
    good = np.array([b for b in rec["person_boxes"] if box_ok(b)], dtype=float)
    n_bad = sum(1 for b in rec["person_boxes"] if b is not None and not box_ok(b))
    if len(good) == 0:
        return {"n_boxes": 0, "n_invalid": n_bad}
    w, h = good[:, 2] - good[:, 0], good[:, 3] - good[:, 1]
    out = {
        "n_boxes": len(good),
        "n_invalid": n_bad,
        "height_px": float(np.median(h)),
        "width_px": float(np.median(w)),
        "area_px": float(np.median(w * h)),
        "height_cv": float(h.std() / h.mean()) if h.mean() else 0.0,
        "height_min_px": float(h.min()),
        "height_max_px": float(h.max()),
    }
    if frame_size:
        fw, fh = frame_size
        out["rel_area"] = out["area_px"] / (fw * fh)
        out["outside_frame"] = int(((good[:, 2] > fw) | (good[:, 3] > fh)).sum())
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def gap_px(a, b) -> float:
    """Distance between two boxes (0 if they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def scene_context(
    rec: dict[str, Any],
    actor: int,
    per_frame: dict[int, list],
    types: dict[int, str],
    occlusion_iou: float,
    near_object_px: float,
) -> dict:
    """Other annotated people and objects around the actor (from KPF geom; MEVA boxes only people
    taking part in some activity, so these are lower bounds)."""
    persons, max_iou, near_obj = [], 0.0, 0
    for f, b in zip(rec["frames"], rec["person_boxes"], strict=True):
        others = [(t, bx) for t, bx in per_frame.get(f, []) if t != actor]
        persons.append(1 + sum(1 for t, _ in others if str(types.get(t, "")).lower() == "person"))
        if b is None:
            continue
        for t, bx in others:
            if str(types.get(t, "")).lower() == "person":
                max_iou = max(max_iou, iou(b, bx))
        near_obj += any(
            str(types.get(t, "")).lower() != "person" and gap_px(b, bx) <= near_object_px
            for t, bx in others
        )
    return {
        "max_persons": max(persons) if persons else 0,
        "median_persons": float(np.median(persons)) if persons else 0.0,
        "max_iou_other_person": round(max_iou, 3),
        "possible_occlusion": max_iou >= occlusion_iou,
        "frames_near_object": near_obj,
    }


# ── F: integrity ─────────────────────────────────────────────────────────────


def integrity(rows: list[dict[str, Any]], records: list[dict[str, Any]], golden: set[str]) -> dict:
    """Checks on split rows and manifest records. Reports, never fixes."""
    split_of = {r["window_id"]: r["split"] for r in rows}
    ids = Counter(r["window_id"] for r in rows)
    inst = Counter((r["clip_id"], r["act_id"]) for r in rows)
    clip_splits = defaultdict(set)
    group_splits = defaultdict(set)
    for r in rows:
        clip_splits[r["clip_id"]].add(r["split"])
        group_splits[group_of(r["clip_id"])].add(r["split"])
    rec_ids = Counter(rec["sample_id"] for rec in records)
    golden_rows = Counter(r["split"] for r in rows if r["clip_id"] in golden)
    return {
        "rows": len(rows),
        "duplicate_window_ids": sum(v > 1 for v in ids.values()),
        "duplicate_instances": sum(v > 1 for v in inst.values()),
        "rows_without_actor": sum(1 for r in rows if not r["actor_id"]),
        "rows_bad_span": sum(1 for r in rows if r["end_frame"] < r["start_frame"]),
        "clips_in_several_splits": sum(len(v) > 1 for v in clip_splits.values()),
        "groups_in_several_splits": sum(len(v) > 1 for v in group_splits.values()),
        "golden_clips_listed": len(golden),
        "golden_rows_by_split": dict(golden_rows),
        "golden_clips_by_split": {
            s: len({r["clip_id"] for r in rows if r["split"] == s and r["clip_id"] in golden})
            for s in SPLITS
        },
        "manifest_records": len(records),
        "rows_missing_from_manifest": len(set(ids) - set(rec_ids)),
        "manifest_ids_not_in_split": len(set(rec_ids) - set(ids)),
        "duplicate_manifest_ids": sum(v > 1 for v in rec_ids.values()),
        "manifest_split_mismatch": sum(
            1 for rec in records if split_of.get(rec["sample_id"], rec["split"]) != rec["split"]
        ),
        "records_with_invalid_box": sum(
            1
            for rec in records
            if any(b is not None and not box_ok(b) for b in rec["person_boxes"])
        ),
        "records_no_object_candidates": sum(
            1 for rec in records if not any(rec.get("object_candidates") or [])
        ),
        "classes": sorted({r["label"] for r in rows}),
        "background_class_present": any(r["label"] in ("background", "none") for r in rows),
    }


# ── pilot subset (P1.1) ──────────────────────────────────────────────────────


def pilot_subset(
    records: list[dict[str, Any]], per_class: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    """Seeded, class-stratified subset of manifest records for a pilot run, e.g.
    per_class={"train": 20, "val": 5}. Never takes test records: the pilot must not touch test."""
    if "test" in per_class:
        raise ValueError("a pilot never uses the test split")
    rng = random.Random(seed)
    out = []
    for split, n in per_class.items():
        by_label = defaultdict(list)
        for r in records:
            if r["split"] == split:
                by_label[r["label"]].append(r)
        for label in sorted(by_label):
            pool = sorted(by_label[label], key=lambda r: r["sample_id"])
            out += rng.sample(pool, min(n, len(pool)))
    return out


# ── E: examples ──────────────────────────────────────────────────────────────


def pick_examples(
    table: list[dict[str, Any]], per_class: int, seed: int, split: str = "train"
) -> list[dict[str, Any]]:
    """Seeded, reproducible picks: per class, one record per person-height tercile (of that class in
    `split`), plus one multi-person, one possible-occlusion and one near-object record per class
    when any exist. `table`: one dict per record with sample_id, label, split, height_px and the
    scene_context fields. Every pick is marked auto_selected (not yet checked by a person)."""
    rng = random.Random(seed)
    picks = []
    for c in sorted({t["label"] for t in table}):
        sub = sorted(
            (t for t in table if t["label"] == c and t["split"] == split and t.get("height_px")),
            key=lambda t: t["sample_id"],
        )
        if not sub:
            continue
        cuts = np.percentile([t["height_px"] for t in sub], [100 / 3, 200 / 3])
        bins = [
            [t for t in sub if t["height_px"] <= cuts[0]],
            [t for t in sub if cuts[0] < t["height_px"] <= cuts[1]],
            [t for t in sub if t["height_px"] > cuts[1]],
        ]
        for name, pool in zip(("small", "medium", "large"), bins[:per_class], strict=False):
            if pool:
                picks.append({**rng.choice(pool), "reason": f"size_{name}"})
        for reason, cond in (
            ("multi_person", lambda t: t.get("max_persons", 0) >= 2),
            ("possible_occlusion", lambda t: t.get("possible_occlusion")),
            ("near_object", lambda t: t.get("frames_near_object", 0) > 0),
        ):
            pool = [t for t in sub if cond(t)]
            if pool:
                picks.append({**rng.choice(pool), "reason": reason})
    for p in picks:
        p["auto_selected"] = True
        p["manually_verified"] = False
    return picks
