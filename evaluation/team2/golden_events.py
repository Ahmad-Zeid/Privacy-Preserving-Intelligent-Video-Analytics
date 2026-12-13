"""Team 2 golden events: turn the hand-filled label sheet into events.jsonl for the scorer.

Rules for the sheet: docs/labeling/team2_golden_events_guide.md.

    python -m evaluation.team2.golden_events LABELS.csv --out team2_golden_events.jsonl

LABELS.csv has one row per true event:

    clip,type,t_start,t_end,note
    2018-03-07.11-00-00.11-05-00.bus.G331,unattended_object,177.0,201.5,"red coat, suitcase"

* clip: a golden event clip (data/splits/golden_tracking_windows.csv or golden_events.csv).
  It becomes `video_id`, spelled as perception/run.py names videos (file name without ".r13...").
* type: an indicator key from configs/indicators.yaml.
* t_start, t_end: seconds from the start of the clip (the yellow number on the labeling videos).
* note: free text; kept in evidence.values.note, with the annotator (--annotator).

Every record is validated against contracts.schemas.Event. The script then scores the labels
against themselves with evaluation.team2.score: every type must come out with precision, recall
and F1 of exactly 1.0, otherwise the file is not what the scorer expects and nothing is written.
A golden clip with no rows simply had no events. The labeled clips, empty ones included, are
written next to the output as <out>.clips.txt, as evaluation/team2/GOLDEN_EVENTS.md asks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from contracts.schemas import Event
from evaluation.team2.score import score

ROOT = Path(__file__).resolve().parents[2]
INDICATORS = ROOT / "configs" / "indicators.yaml"
SPLITS = ROOT / "data" / "splits"
RULE = "human_label"  # evidence.rule of every hand label (evaluation/team2/GOLDEN_EVENTS.md)
CLIP_SECONDS = 300.0  # MEVA clips are 5 minutes


def golden_event_clips(splits: Path = SPLITS) -> list[str]:
    """Decision 0008's golden event clips: tracking clips (B) + event clips (C)."""
    clips = []
    for name in ("golden_tracking_windows.csv", "golden_events.csv"):
        with open(splits / name, newline="", encoding="utf-8") as f:
            clips += [r["clip"] for r in csv.DictReader(f)]
    return list(dict.fromkeys(clips))


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in rows if any(r.values())]  # skip empty lines


def build_events(
    rows: list[dict], known_types: set[str], clips: list[str], annotator: str = ""
) -> list[Event]:
    errors, events = [], []
    for n, r in enumerate(rows, start=2):  # row 1 is the header
        where = f"row {n}"
        if r.get("clip") not in clips:
            errors.append(f"{where}: clip {r.get('clip')!r} is not a golden event clip")
            continue
        if r.get("type") not in known_types:
            errors.append(f"{where}: type {r.get('type')!r} is not in indicators.yaml")
            continue
        try:
            t0, t1 = float(r["t_start"]), float(r["t_end"])
        except (KeyError, ValueError):
            errors.append(f"{where}: t_start / t_end must be numbers of seconds")
            continue
        if not 0 <= t0 <= t1 <= CLIP_SECONDS:
            errors.append(f"{where}: need 0 <= t_start <= t_end <= {CLIP_SECONDS:.0f}")
            continue
        events.append(
            Event(
                event_id=f"golden-{r['clip']}-{r['type']}-{t0:.1f}",
                video_id=r["clip"],
                type=r["type"],
                t_start=round(t0, 2),
                t_end=round(t1, 2),
                confidence=1.0,
                evidence={
                    "rule": RULE,
                    "values": {"annotator": annotator, "note": r.get("note", "")},
                },
            )
        )
    dups = [k for k, c in Counter(e.event_id for e in events).items() if c > 1]
    if dups:
        errors.append(f"the same event is listed twice: {dups}")
    if errors:
        raise SystemExit("Label sheet has problems:\n  " + "\n  ".join(errors))
    return sorted(events, key=lambda e: (e.video_id, e.t_start, e.type))


def self_check(events: list[Event], cfg: dict) -> dict:
    """Score the labels against themselves: anything below 1.0 means a format mismatch."""
    s = score(events, events, cfg)
    for t, c in s["events"]["per_type"].items():
        if (c["fp"], c["fn"]) != (0, 0):
            raise SystemExit(f"Self-check failed for {t}: the scorer does not read these labels.")
    return s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("labels", type=Path, help="the filled-in label sheet (CSV)")
    p.add_argument("--out", type=Path, required=True, help="events.jsonl to write")
    p.add_argument("--indicators", type=Path, default=INDICATORS)
    p.add_argument("--annotator", default="", help="who labeled the sheet")
    a = p.parse_args(argv)

    cfg = yaml.safe_load(a.indicators.read_text(encoding="utf-8"))
    clips = golden_event_clips()
    events = build_events(read_rows(a.labels), set(cfg["indicators"]), clips, a.annotator)
    if events:
        s = self_check(events, cfg)
        print(f"self-check vs evaluation.team2.score: micro F1 {s['events']['micro']['f1']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e.model_dump(mode="json")) + "\n" for e in events)

    clips_file = a.out.with_name(a.out.name + ".clips.txt")
    clips_file.write_text("".join(c + "\n" for c in clips), encoding="utf-8")
    per_clip = Counter(e.video_id for e in events)
    print(f"{len(events)} events from {len(per_clip)} of {len(clips)} golden clips -> {a.out}")
    for c in clips:
        kinds = Counter(e.type for e in events if e.video_id == c)
        print(f"  {c}: {dict(kinds) if kinds else 'no events'}")
    print(f"labeled clips -> {clips_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
