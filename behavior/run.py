"""tracks.jsonl -> ownership.jsonl + events.jsonl.

Ownership: the rules baseline (behavior/ownership/rules.py, configs/ownership/rules.yaml).
Events: PLACEHOLDER abandoned rule.

python -m behavior.run path/to/tracks.jsonl --out-dir path/to/outputs/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from behavior.events.abandoned import abandoned_events
from behavior.ownership.rules import compute_ownership
from contracts.validate import iter_records

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def run(tracks_path: Path, out_dir: Path) -> tuple[int, int]:
    indicators = yaml.safe_load((CONFIGS / "indicators.yaml").read_text())["indicators"]
    ownership_cfg = yaml.safe_load((CONFIGS / "ownership" / "rules.yaml").read_text())
    frames = list(iter_records("tracks", tracks_path))  # validates every line on the way in

    ownership = compute_ownership(frames, ownership_cfg, indicators)
    events = abandoned_events(ownership, indicators)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("ownership", ownership), ("events", events)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(r.model_dump_json() + "\n" for r in records)
    print(f"{len(ownership)} ownership frames, {len(events)} events -> {out_dir}")
    return len(ownership), len(events)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("tracks", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    run(a.tracks, a.out_dir)


if __name__ == "__main__":
    main()
