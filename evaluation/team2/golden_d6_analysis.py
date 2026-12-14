"""Failure analysis of D6 (Team 1's tracks on the golden event clips) and its comparison with D5.

    python -m evaluation.team2.golden_d6_analysis --d6 outputs/p1-golden-events-d6 \\
        --d5 outputs/p1-golden-events --truth GOLDEN.jsonl --tracks TEAM1_GOLDEN_DIR \\
        --out outputs/p1-golden-events-d6/analysis.json [--figure docs/results/figures/x.png]

Reads only finished outputs: golden_eval.json of both runs, the golden labels, Team 1's tracks and
the events each D6 run wrote. Nothing is rerun, tuned or rescored differently: per-type counts are
golden_eval's own. Added here:
- per labelled event, whether Team 1's tracks hold any object box during the labelled interval
  (the labels name no object, so this says an object box *exists*, not that it is the right one);
- per false positive, the object's class, how long its track lasts and whether it is there from the
  first frame (scene furniture the detector calls a bag cannot be left by anyone);
- near misses: labelled events whose nearest prediction of the same type lies within 30 s;
- D5 vs D6 per type, with which numbers can be compared (same labels and scorer; D5 could not see
  the objects of the 9 unattended/abandoned labels, so only handoff/taken_by_non_owner compare).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from contracts.schemas import Event
from contracts.validate import iter_records

RUNS = ("transformer", "rules")
NEAR_S = 30.0
FIRST_FRAME_S = 1.0


def object_tracks(tracks: Path) -> tuple[dict[int, dict], list[tuple[float, set[int]]]]:
    """Per non-person track: class, first and last time, frames seen; per frame, the object ids."""
    info: dict[int, dict] = {}
    frames = []
    for fr in iter_records("tracks", tracks):
        ids = set()
        for t in fr.tracks:
            if t.cls == "person":
                continue
            ids.add(t.track_id)
            d = info.setdefault(t.track_id, {"cls": Counter(), "first": fr.t, "last": fr.t, "n": 0})
            d["cls"][t.cls] += 1
            d["last"], d["n"] = fr.t, d["n"] + 1
        frames.append((fr.t, ids))
    return info, frames


def label_presence(event: Event, frames: list[tuple[float, set[int]]]) -> dict:
    inside = [ids for t, ids in frames if event.t_start <= t <= event.t_end]
    n = len(inside) or 1
    counts = Counter(i for ids in inside for i in ids)
    return {
        "share_frames_with_object": round(sum(bool(ids) for ids in inside) / n, 3),
        "objects_over_90pct_of_interval": sum(c >= 0.9 * n for c in counts.values()),
    }


def fp_profile(event: dict, info: dict[int, dict]) -> dict:
    objs = [info[o] for o in event["objects"] if o in info]
    return {
        "clip": event["video_id"],
        "type": event["type"],
        "t": event["t_start"],
        "object_cls": sorted({o["cls"].most_common(1)[0][0] for o in objs}),
        "object_from_first_frame": any(o["first"] <= FIRST_FRAME_S for o in objs),
        "object_track_s": round(max((o["last"] - o["first"] for o in objs), default=0.0), 1),
    }


def near_misses(failures: dict) -> list[dict]:
    out = []
    for m in failures["missed"]:
        n = m.get("nearest_same_type")
        if n is not None and abs(n["offset_s"]) <= NEAR_S:
            out.append({"clip": m["video_id"], "type": m["type"], "t_start": m["t_start"],
                        "nearest_same_type_offset_s": n["offset_s"]})  # fmt: skip
    return out


def compare(d5: dict, d6: dict, types: list[str]) -> list[dict]:
    rows = []
    for t in types:
        row = {"type": t, "n_true": d6["results"]["team1/rules"]["per_type"][t]["n_true"]}
        for run in RUNS:
            for name, res, key in (("d5", d5, f"gt/{run}"), ("d6", d6, f"team1/{run}")):
                p = res["results"][key]["per_type"][t]
                row[f"{name}_{run}"] = {k: p[k] for k in ("tp", "fp", "fn", "f1")}
        row["comparable"] = t in ("handoff", "taken_by_non_owner")
        rows.append(row)
    return rows


def analyse(d6_dir: Path, d5_dir: Path, truth: Path, tracks_dir: Path) -> dict:
    d6 = json.loads((d6_dir / "golden_eval.json").read_text(encoding="utf-8"))
    d5 = json.loads((d5_dir / "golden_eval.json").read_text(encoding="utf-8"))
    if d6["truth"] != d5["truth"] or d6["clips"] != d5["clips"]:
        raise SystemExit("D5 and D6 were scored on different labels or clips: not comparable")
    true = [Event.model_validate_json(x) for x in truth.read_text().splitlines() if x.strip()]
    labels, fps = [], defaultdict(list)
    for clip in d6["clips"]:
        info, frames = object_tracks(tracks_dir / clip / "tracks.jsonl")
        for e in (e for e in true if e.video_id == clip):
            labels.append({"clip": clip, "type": e.type, "t_start": e.t_start, "t_end": e.t_end,
                           **label_presence(e, frames)})  # fmt: skip
        for run in RUNS:
            ev = d6_dir / "runs" / "team1" / run / clip / "events.jsonl"
            if ev.exists():
                fps[run] += [fp_profile(json.loads(x), info) for x in ev.read_text().splitlines()]
    summary = {}
    for run in RUNS:
        r = d6["results"][f"team1/{run}"]
        fp_ids = {(m["video_id"], m["type"], m["t_start"])  # golden_eval's own false positives
                  for m in r["failures"]["unlabeled_predictions"]}  # fmt: skip
        prof = [p for p in fps[run] if (p["clip"], p["type"], p["t"]) in fp_ids]
        tps = [p for p in fps[run] if (p["clip"], p["type"], p["t"]) not in fp_ids
               and p["type"] in d6["scored_types"]]  # fmt: skip
        summary[run] = {
            "micro": r["micro"],
            "macro_f1_supported_types": r["macro_f1_supported_types"],
            "per_type": {t: {k: r["per_type"][t].get(k) for k in
                             ("n_true", "n_pred", "tp", "fp", "fn", "precision", "recall", "f1",
                              "precision_ci95", "recall_ci95")} for t in d6["scored_types"]},
            "per_clip": {c: v["scored"] for c, v in r["per_clip"].items()},
            "false_positives_by_object_cls": dict(
                Counter(c for p in prof for c in p["object_cls"])),
            "false_positives_on_objects_there_from_first_frame": sum(
                p["object_from_first_frame"] for p in prof),
            "n_false_positives_profiled": len(prof),
            "true_positives": tps,
            "near_misses_within_30s": near_misses(r["failures"]),
        }  # fmt: skip
    return {
        "d6_commit": d6["commit"],
        "d5_commit": d5["commit"],
        "truth": d6["truth"],
        "scored_types": d6["scored_types"],
        "rgb_dir": d6.get("rgb_dir"),
        "d6": summary,
        "label_object_presence": labels,
        "d5_vs_d6": compare(d5, d6, d6["scored_types"]),
        "predictions": dict(fps),
    }


def figure(res: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.team2.p1_final_figures import C_FUS, C_INK, C_KP, _style

    _style(plt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    short = {"unattended_object": "unattended", "abandoned_object": "abandoned",
             "handoff": "handoff", "taken_by_non_owner": "taken by non-owner"}  # fmt: skip
    lab = res["label_object_presence"]
    names = [f"{x['clip'][-4:]} {short[x['type']]} {x['t_start']:.0f} s" for x in lab]
    vals = [x["share_frames_with_object"] for x in lab]
    a1.scatter(vals, range(len(lab)), color=C_KP, s=40, zorder=3)
    for i, v in enumerate(vals):
        a1.text(min(v, 1.0) + 0.03, i, f"{v:.0%}", va="center", fontsize=8, color=C_INK)
    a1.set_yticks(range(len(lab)), names, fontsize=8)
    a1.invert_yaxis()
    a1.set_xlim(0, 1.15)
    a1.set_xlabel("share of the labelled interval with ≥1 Team 1 object box (any object)")
    a1.set_title("D6: some object box exists in every labelled interval")
    rows = res["d5_vs_d6"]
    y = range(len(rows))
    for run, col in (("transformer", C_FUS), ("rules", C_KP)):
        d5 = [r[f"d5_{run}"]["fp"] for r in rows]
        d6 = [r[f"d6_{run}"]["fp"] for r in rows]
        off = -0.15 if run == "transformer" else 0.15
        for i, (a, b) in enumerate(zip(d5, d6, strict=True)):
            a2.plot([max(a, 0.8), b], [i + off] * 2, color=col, lw=1.2, alpha=0.6)
        a2.scatter(
            [max(a, 0.8) for a in d5],
            [i + off for i in y],
            facecolors="white",
            edgecolors=col,
            s=40,
            zorder=3,
            label=f"{run}, D5 (MEVA boxes)",
        )
        a2.scatter(d6, [i + off for i in y], color=col, s=40, zorder=3,
                   label=f"{run}, D6 (Team 1 tracks)")  # fmt: skip
        for i, r in enumerate(rows):
            a2.text(d6[i] * 1.15, i + off, f"TP {r[f'd6_{run}']['tp']}/{r['n_true']}",
                    va="center", fontsize=7, color=C_INK)  # fmt: skip
    a2.set_xscale("log")
    a2.set_xlim(0.6, 400)
    a2.set_yticks(list(y), [short[r["type"]] for r in rows], fontsize=9)
    a2.invert_yaxis()
    a2.set_xlabel("false positives (log; D5 zero drawn at 0.8)")
    a2.set_title("D5 → D6: false positives per indicator, true positives labelled")
    a2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.suptitle("Golden event clips, D6 on Team 1's frozen tracks (8 clips, 11 labelled events)",
                 y=1.02)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d6", type=Path, required=True)
    p.add_argument("--d5", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figure", type=Path)
    a = p.parse_args(argv)
    res = analyse(a.d6, a.d5, a.truth, a.tracks)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.figure:
        figure(res, a.figure)


if __name__ == "__main__":
    main()
