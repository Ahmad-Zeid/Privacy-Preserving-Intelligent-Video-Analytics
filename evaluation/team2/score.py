"""Team 2 scoring command: event precision / recall / F1 per indicator, and ownership scores.

    python -m evaluation.team2.score --true-events T.jsonl --pred-events P.jsonl
    python -m evaluation.team2.score --true-events T.jsonl --pred-events P.jsonl \\
        --true-ownership TO.jsonl --pred-ownership PO.jsonl --out scores.json

Files are events.jsonl / ownership.jsonl (contracts/schemas.py); every line is validated. The match
tolerance and the list of event types come from configs/indicators.yaml. The JSON written with --out
records the git commit and the input files, so a number in the report can be traced back.

Score on held-out data only at the end: tune thresholds and pick models on the validation split,
never on the test split or the golden set.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import yaml

from contracts.schemas import Event, OwnershipFrame
from contracts.validate import iter_records
from evaluation.common.event_matching import counts_by_type, match_events, summarize
from evaluation.team2.ownership_metrics import owner_metrics

INDICATORS = Path(__file__).resolve().parents[2] / "configs" / "indicators.yaml"


def score(
    true_events: list[Event],
    pred_events: list[Event],
    indicators_cfg: dict,
    true_ownership: list[OwnershipFrame] | None = None,
    pred_ownership: list[OwnershipFrame] | None = None,
) -> dict:
    """All Team 2 scores as one dict. `indicators_cfg` is the whole parsed indicators.yaml."""
    known = set(indicators_cfg["indicators"])
    for name, evs in (("true", true_events), ("predicted", pred_events)):
        unknown = sorted({e.type for e in evs} - known)
        if unknown:
            raise ValueError(f"{name} events use types not in indicators.yaml: {unknown}")
    extra_videos = sorted({e.video_id for e in pred_events} - {e.video_id for e in true_events})
    if extra_videos:  # a labeled video with no events is normal; a wrong file mix is not
        warnings.warn(
            f"predicted events on videos with no true events (all count as false positives): "
            f"{extra_videos}",
            stacklevel=2,
        )

    defaults = indicators_cfg["defaults"]
    by_type = counts_by_type(
        match_events(pred_events, true_events, defaults["event_match_tolerance_s"])
    )
    out = {
        "event_match_tolerance_s": defaults["event_match_tolerance_s"],
        "events": {
            "per_type": {k: c.as_dict() for k, c in by_type.items()},
            **summarize(by_type),
        },
    }
    if true_ownership is not None and pred_ownership is not None:
        # Pair frames up to half a sampling step apart.
        out["ownership"] = owner_metrics(
            pred_ownership, true_ownership, 0.5 / defaults["sample_fps"]
        )
    return out


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _num(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def print_report(s: dict) -> None:
    ev = s["events"]
    print(f"Events (match if same type and start within +/-{s['event_match_tolerance_s']} s)")
    print(
        f"{'type':<24}{'true':>6}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>8}"
        f"{'delay_s':>9}{'end_err_s':>11}"
    )
    rows = [*ev["per_type"].items(), ("ALL (micro)", ev["micro"])]
    for name, c in rows:
        print(
            f"{name:<24}{c['n_true']:>6}{c['n_pred']:>6}{c['tp']:>5}{c['fp']:>5}{c['fn']:>5}"
            f"{c['precision']:>8.3f}{c['recall']:>8.3f}{c['f1']:>8.3f}"
            f"{_num(c['mean_delay_s']):>9}{_num(c['mean_end_error_s']):>11}"
        )
    print(f"macro F1 over {ev['n_types']} types: {ev['macro_f1']:.3f}")
    print(
        "delay_s: mean (predicted - true) start of matches; end_err_s: mean |predicted - true| end"
    )
    if "ownership" in s:
        o, ttc = s["ownership"], s["ownership"]["time_to_correct_owner"]
        print(f"\nOwner accuracy: {o['owner_accuracy']}  ({o['n_owner_samples']} object-frames)")
        print(f"State accuracy: {o['state_accuracy']}  ({o['n_state_samples']} object-frames)")
        print(
            f"Time to correct owner: found in {ttc['found_rate']} of {ttc['n_stretches']} "
            f"stretches, mean {ttc['mean_s']} s, median {ttc['median_s']} s"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--true-events", type=Path, required=True)
    p.add_argument("--pred-events", type=Path, required=True)
    p.add_argument("--true-ownership", type=Path)
    p.add_argument("--pred-ownership", type=Path)
    p.add_argument("--indicators", type=Path, default=INDICATORS)
    p.add_argument("--out", type=Path, help="write all scores (and per-stretch details) as JSON")
    a = p.parse_args(argv)
    if (a.true_ownership is None) != (a.pred_ownership is None):
        p.error("give both --true-ownership and --pred-ownership, or neither")

    ownership = {}
    if a.true_ownership is not None:
        ownership = {
            "true_ownership": list(iter_records("ownership", a.true_ownership)),
            "pred_ownership": list(iter_records("ownership", a.pred_ownership)),
        }
    s = score(
        list(iter_records("events", a.true_events)),
        list(iter_records("events", a.pred_events)),
        yaml.safe_load(a.indicators.read_text(encoding="utf-8")),
        **ownership,
    )
    print_report(s)
    if a.out is not None:
        s["run"] = {
            "git_commit": git_commit(),
            "inputs": {k: str(v) for k, v in vars(a).items() if isinstance(v, Path)},
        }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"\nscores -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
