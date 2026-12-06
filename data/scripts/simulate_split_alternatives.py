"""Compare alternatives to Team 2's MEVA split and print the table in decision 0008.

    uv run python data/scripts/simulate_split_alternatives.py --data-root ..

--data-root is the folder holding a clone of meva-data-repo, as for make_split.py (~5 minutes).
Reads Team 2's data/scripts/make_split.py from the git ref in
configs/splits/split_alternatives.yaml (or --make-split), runs it in a temporary folder unchanged
and with other clip groupings, and prints one table row per option:

  current     date + start hour (her script unchanged; checked against her committed CSVs)
  date        her algorithm, clips grouped by date
  date+crit   by date, best of all date assignments that meet the config's criteria
  halfday     her algorithm, morning/afternoon blocks of a date (apart only if far enough)
  buffer      current split minus train/valid clips within buffer_hours of a test hour

Writes nothing outside the temporary folder.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/splits/split_alternatives.yaml"
SPLITS = ("train", "val", "test")
GROUP_LINE = '            a.update(clip_id=clip, group=f"{date}.{start[:2]}")'
NEW_GROUP_LINE = (
    '            a.update(clip_id=clip, group=_GROUPS[clip] if _GROUPS else f"{date}.{start[:2]}")'
)
HOOK = """
import json as _json  # added by simulate_split_alternatives.py
_FILE = os.environ.get("SPLIT_GROUPS")
_GROUPS = _json.load(open(_FILE)) if _FILE else None
"""

Split = dict[str, list[dict[str, str]]]  # split -> window rows (clip_id, label, ...)


def secs(t: str) -> int:
    h, m, s = map(int, t.split("-"))
    return h * 3600 + m * 60 + s


def date_of(clip: str) -> str:
    return clip.split(".")[0]


def hour_of(clip: str) -> int:
    return int(clip.split(".")[1][:2])


def site_of(clip: str) -> str:
    return clip.split(".")[3]


def halfday_groups(clips: list[str], split_hour: int, min_gap_hours: float) -> dict[str, str]:
    """Clip -> 'date.am' / 'date.pm', or 'date' when the two blocks are less than the gap apart."""
    by_date: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for c in clips:
        _, start, end = c.split(".")[:3]
        by_date[date_of(c)].append((secs(start), secs(end), c))
    cut = split_hour * 3600
    out = {}
    for d, xs in by_date.items():
        am = [x for x in xs if x[0] < cut]
        pm = [x for x in xs if x[0] >= cut]
        apart = bool(am and pm) and (
            min(x[0] for x in pm) - max(x[1] for x in am) >= min_gap_hours * 3600
        )
        for start, _, c in xs:
            out[c] = f"{d}.{'am' if start < cut else 'pm'}" if apart else d
    return out


def drop_buffer(split: Split, hours: int) -> Split:
    """Remove train/valid windows whose clip starts within `hours` of a test hour, same date."""
    test_hours = {(date_of(r["clip_id"]), hour_of(r["clip_id"])) for r in split["test"]}

    def near(c: str) -> bool:
        return any(date_of(c) == d and abs(hour_of(c) - h) <= hours for d, h in test_hours)

    return {
        s: [r for r in rows if s == "test" or not near(r["clip_id"])] for s, rows in split.items()
    }


def check(n_test: int, n_all: int, sites: set[str], counts: dict[str, Counter], crit) -> bool:
    """The config's criteria, from clip counts, test sites and window counts per split."""
    lo, hi = crit["test_clip_share"]
    enough = all(
        counts[s][label] >= n
        for label, n in crit["min_windows_valid_and_test"].items()
        for s in ("val", "test")
    )
    return lo <= n_test / n_all <= hi and set(crit["test_sites"]) <= sites and enough


def meets(split: Split, crit: dict[str, Any]) -> bool:
    clips = {s: {r["clip_id"] for r in rows} for s, rows in split.items()}
    counts = {s: Counter(r["label"] for r in split[s]) for s in ("val", "test")}
    sites = {site_of(c) for c in clips["test"]}
    return check(len(clips["test"]), sum(map(len, clips.values())), sites, counts, crit)


def best_by_date(rows: list[dict[str, str]], ratios, crit: dict[str, Any]) -> Split:
    """Of all ways to put whole dates into train/val/test that meet `crit`, the one closest to
    `ratios` per class (her score: sum of squared share gaps)."""
    dates = sorted({date_of(r["clip_id"]) for r in rows})
    labels = sorted({r["label"] for r in rows})
    total = Counter(r["label"] for r in rows)
    clips = {d: {r["clip_id"] for r in rows if date_of(r["clip_id"]) == d} for d in dates}
    wins = {d: Counter(r["label"] for r in rows if date_of(r["clip_id"]) == d) for d in dates}
    n_all = sum(map(len, clips.values()))
    best, best_err = None, None
    for assign in itertools.product(SPLITS, repeat=len(dates)):
        part = {s: [d for d, k in zip(dates, assign, strict=True) if k == s] for s in SPLITS}
        if not all(part.values()):
            continue
        got = {s: sum((wins[d] for d in part[s]), Counter()) for s in SPLITS}
        test_clips = set().union(*(clips[d] for d in part["test"]))
        sites = {site_of(c) for c in test_clips}
        if not check(len(test_clips), n_all, sites, got, crit):
            continue
        err = sum(
            (got[s][lab] / total[lab] - r) ** 2
            for lab in labels
            for s, r in zip(SPLITS, ratios, strict=True)
        )
        if best_err is None or err < best_err:
            best, best_err = part, err
    if best is None:
        raise ValueError("no date assignment meets the criteria")
    where = {d: s for s, ds in best.items() for d in ds}
    return {s: [r for r in rows if where[date_of(r["clip_id"])] == s] for s in SPLITS}


def run_make_split(source: str, data_root: str, work: Path, name: str, groups=None) -> Split:
    """Run her script, patched only to read clip groups from a file when given, into work/name."""
    if GROUP_LINE not in source:
        raise ValueError("make_split.py changed: its grouping line was not found")
    patched = source.replace(GROUP_LINE, NEW_GROUP_LINE)
    patched = patched.replace("\nREPO_SPLITS = ", HOOK + "\nREPO_SPLITS = ", 1)
    script = work / "make_split_sim.py"
    script.write_text(patched, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "SPLIT_GROUPS"}
    if groups is not None:
        path = work / f"{name}_groups.json"
        path.write_text(json.dumps(groups))
        env["SPLIT_GROUPS"] = str(path)
    out = work / name
    cmd = [sys.executable, str(script), "--data-root", data_root, "--out", str(out)]
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    return {s: list(csv.DictReader(open(out / f"{s}.csv", encoding="utf-8"))) for s in SPLITS}


def git_show(ref_path: str) -> str:
    cmd = ["git", "-C", str(REPO), "show", ref_path]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def row(name: str, split: Split, crit: dict[str, Any]) -> str:
    clips = {s: {r["clip_id"] for r in rows} for s, rows in split.items()}
    n = {s: len(clips[s]) for s in SPLITS}
    days = len({date_of(c) for c in clips["test"]})
    share = 100 * n["test"] / sum(n.values())
    ok = "yes" if meets(split, crit) else "no"
    return (
        f"| {name} | {n['train']} / {n['val']} / {n['test']} | {share:.1f} % | "
        f"{len(split['train']):,} | {n['val']} | {ok} | {days} |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"), help="has meva-data-repo/")
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--make-split", help="make_split.py to use (default: the config's git ref)")
    a = p.parse_args()
    if not a.data_root:
        raise SystemExit("Give --data-root (folder with meva-data-repo) or set $DATA_ROOT.")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    crit, ref = cfg["criteria"], cfg["make_split_ref"]
    if a.make_split:
        source = Path(a.make_split).read_text(encoding="utf-8")
    else:
        source = git_show(f"{ref}:data/scripts/make_split.py")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "make_split.py").write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("make_split", work / "make_split.py")
        her = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(her)  # constants only: main() does not run on import
        print(f"make_split.py: seed {her.SEED}, {her.TRIES} tries, window target {her.RATIOS}")

        current = run_make_split(source, a.data_root, work, "current")
        if not a.make_split:
            same = all(
                git_show(f"{ref}:data/splits/{s}.csv").splitlines()
                == (work / "current" / f"{s}.csv").read_text(encoding="utf-8").splitlines()
                for s in SPLITS
            )
            print(f"unchanged run reproduces {ref}'s train/val/test.csv: {'yes' if same else 'NO'}")
        rows = [r for s in SPLITS for r in current[s]]
        clips = sorted({r["clip_id"] for r in rows})
        by_date = {c: date_of(c) for c in clips}
        halfday = halfday_groups(clips, **cfg["halfday"])
        buffer = cfg["buffer_hours"]
        options = {
            "Current: date + start hour": current,
            "By date, her algorithm": run_make_split(source, a.data_root, work, "date", by_date),
            "By date, criteria enforced": best_by_date(rows, her.RATIOS, crit),
            "Half-day blocks": run_make_split(source, a.data_root, work, "halfday", halfday),
            f"Current + {buffer} h buffer": drop_buffer(current, buffer),
        }
    print()
    print(
        "| Option | Clips train / valid / test | Test share of clips | Train windows left "
        "| Valid clips | Meets criteria | Test days |"
    )
    print("|---|---|---|---|---|---|---|")
    for name, split in options.items():
        print(row(name, split, crit))


if __name__ == "__main__":
    main()
