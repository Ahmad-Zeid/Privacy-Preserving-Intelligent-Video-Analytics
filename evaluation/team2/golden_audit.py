"""Audit of Team 2's golden event labels before they are used to score the event engine.

Read-only: the label sheet and its events.jsonl are checked, never changed. Findings that need a
human decision are listed under `for_review`; nothing is resolved from model output (no pipeline
output is read here).

    python -m evaluation.team2.golden_audit --labels LABELS.csv --events EVENTS.jsonl \\
        --clips EVENTS.jsonl.clips.txt --ann-dir MEVA_ANN --out OUT_DIR

Checks:
* the clip list is exactly the golden event clips (data/splits, decision 0008 part B + C);
* every row: known clip and indicator type, 0 <= t_start <= t_end <= clip length (from MEVA's
  geom.yml at `video_fps`), no duplicates, a schema-valid Event;
* events.jsonl is exactly the CSV (same clip, type, start, end and note per row);
* indicator logic: each abandoned stretch lies inside an unattended stretch of the same clip that
  starts no later (more than 3 m implies more than 2 m), and unattended / abandoned stretches last
  at least `min_duration_s` unless cut by the clip end;
* which indicators can be scored at all (zone indicators need configs/zones files);
* MEVA's own human activity labels near each event (checklist of the labeling guide), and whether
  MEVA's boxes contain a bag/other object at the event time (what D5 can see).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from behavior.ownership import meva_pairs
from contracts.schemas import Event
from evaluation.team2.meva_events import CONFIGS, ROOT, SPLITS

ZONE_TYPES = {"object_left_in_zone", "restricted_zone_entry", "loitering"}
# MEVA activities worth comparing with each indicator (human labels, not model output)
MEVA_NEAR = {
    "person_puts_down_object": "put_down",
    "person_picks_up_object": "pick_up",
    "person_transfers_object": "transfer",
    "person_abandons_package": "abandon",
    "person_carries_heavy_object": "carry",
}
NEAR_S = 10.0  # MEVA activities within this many seconds of an event are listed


def golden_event_clips(splits: Path = SPLITS) -> list[str]:
    clips = []
    for name in ("golden_tracking_windows.csv", "golden_events.csv"):
        with open(splits / name, newline="", encoding="utf-8") as f:
            clips += [r["clip"] for r in csv.DictReader(f)]
    return list(dict.fromkeys(clips))


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in rows if any(r.values())]


def clip_seconds(clip: str) -> float:
    """Video length from the MEVA clip name: date.HH-MM-SS.HH-MM-SS.site.camera."""
    a, b = (
        sum(int(x) * m for x, m in zip(t.split("-"), (3600, 60, 1), strict=True))
        for t in clip.split(".")[1:3]
    )
    return float(b - a)


def objects_at(ann: Path, clip: str, t0: float, t1: float, fps: int, kinds: set[str]) -> int:
    """Number of MEVA tracks of `kinds` with a box between t0 and t1 seconds."""
    types = meva_pairs.read_types(ann / f"{clip}.types.yml")
    lo, hi = int(t0 * fps), int(t1 * fps)
    per_frame = meva_pairs.read_geom(ann / f"{clip}.geom.yml", lambda f: lo <= f <= hi)
    return len({tid for boxes in per_frame.values() for tid, _ in boxes if types.get(tid) in kinds})


def audit(labels: Path, events: Path, clips_file: Path, ann: Path) -> dict:
    cfg = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())
    fps = yaml.safe_load((CONFIGS / "meva_eval.yaml").read_text())["video_fps"]
    golden = golden_event_clips()
    listed = clips_file.read_text().split()
    rows = read_rows(labels)
    jsonl = [Event.model_validate_json(x) for x in events.read_text().splitlines() if x.strip()]
    errors, review = [], []

    if sorted(listed) != sorted(golden):
        errors.append(
            f"clips file {sorted(set(listed) ^ set(golden))} differs from the golden list"
        )
    length = {c: clip_seconds(c) for c in golden}
    keys = Counter((r["clip"], r["type"], r["t_start"]) for r in rows)
    errors += [f"duplicate row {k}" for k, n in keys.items() if n > 1]
    for n, r in enumerate(rows, start=2):
        if r["clip"] not in golden:
            errors.append(f"row {n}: unknown clip {r['clip']}")
            continue
        if r["type"] not in cfg["indicators"]:
            errors.append(f"row {n}: unknown type {r['type']}")
        t0, t1 = float(r["t_start"]), float(r["t_end"])
        if not 0 <= t0 <= t1 <= length[r["clip"]]:
            errors.append(f"row {n}: times {t0}-{t1} outside 0-{length[r['clip']]}")

    as_csv = sorted(
        (r["clip"], r["type"], float(r["t_start"]), float(r["t_end"]), r["note"]) for r in rows
    )
    as_jsonl = sorted(
        (e.video_id, e.type, e.t_start, e.t_end, (e.evidence.values or {}).get("note", ""))
        for e in jsonl
    )
    if as_csv != as_jsonl:
        errors.append("events.jsonl does not match the label sheet row for row")
    rules = {e.evidence.rule for e in jsonl}
    if rules != {"human_label"}:
        errors.append(f"evidence.rule is {rules}, expected human_label only")

    per_event = []
    for e in sorted(jsonl, key=lambda e: (e.video_id, e.t_start, e.type)):
        spec = cfg["indicators"][e.type]
        censored = e.t_end >= length[e.video_id] - 0.5
        d = {
            "clip": e.video_id,
            "type": e.type,
            "t_start": e.t_start,
            "t_end": e.t_end,
            "duration_s": round(e.t_end - e.t_start, 2),
            "ends_at_clip_end": censored,
            "note": (e.evidence.values or {}).get("note", ""),
        }
        if "min_duration_s" in spec and d["duration_s"] < spec["min_duration_s"] and not censored:
            review.append(
                f"{e.video_id} {e.type} {e.t_start}: {d['duration_s']} s < min_duration_s"
            )
        if e.type == "abandoned_object":
            host = [
                u
                for u in jsonl
                if u.video_id == e.video_id
                and u.type == "unattended_object"
                and u.t_start <= e.t_start
                and u.t_end >= e.t_end
            ]
            d["inside_unattended"] = bool(host)
            if not host:
                errors.append(
                    f"{e.video_id} abandoned {e.t_start}: no unattended stretch contains it"
                )
        acts = meva_pairs.read_activities(ann / f"{e.video_id}.activities.yml", MEVA_NEAR)
        d["meva_activities_near"] = sorted(
            (a["label"], round(a["span"][0] / fps, 1), round(a["span"][1] / fps, 1))
            for a in acts
            if a["span"][0] / fps <= e.t_end + NEAR_S and a["span"][1] / fps >= e.t_start - NEAR_S
        )
        kinds = set(meva_pairs.load_config()["object_types"])
        d["meva_objects_boxed"] = objects_at(ann, e.video_id, e.t_start, e.t_end, fps, kinds)
        if d["meva_objects_boxed"] == 0:
            review.append(
                f"{e.video_id} {e.type} {e.t_start}: MEVA has no bag/other box at this time,"
                " so the ground-truth-track run (D5) cannot see the object"
            )
        per_event.append(d)
    for note_flag in ("borderline", "unsure", "unclear", "may be"):
        review += [
            f"{d['clip']} {d['type']} {d['t_start']}: annotator note says '{d['note']}'"
            for d in per_event
            if note_flag in d["note"].lower()
        ]

    types = list(cfg["indicators"])
    counts = {
        c: {t: sum(e.video_id == c and e.type == t for e in jsonl) for t in types} for c in golden
    }
    cameras = sorted({c.rsplit(".", 1)[-1] for c in golden})
    has_zones = any((CONFIGS / "zones" / f"{cam}.yaml").exists() for cam in cameras)
    return {
        "inputs": {
            p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
            for p in (labels, events, clips_file)
        },
        "clips": golden,
        "clip_seconds": length,
        "n_events": len(jsonl),
        "events_per_type": dict(Counter(e.type for e in jsonl)),
        "events_per_clip": counts,
        "unscorable_types": sorted(ZONE_TYPES) if not has_zones else [],
        "types_without_support": sorted(
            t for t in types if t not in ZONE_TYPES and not any(e.type == t for e in jsonl)
        ),
        "errors": errors,
        "for_review": list(dict.fromkeys(review)),
        "events": per_event,
        "root": str(ROOT),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--ann-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = audit(a.labels, a.events, a.clips, a.ann_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "golden_audit.json").write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: res[k] for k in ("n_events", "events_per_type", "errors", "for_review")}, indent=1
        )
    )
    if res["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
