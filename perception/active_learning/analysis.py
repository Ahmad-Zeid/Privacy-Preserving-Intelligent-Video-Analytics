"""Analysis of the active-learning experiment (P2, notebook part f). CPU only, after golden_dets.

    from perception.active_learning.analysis import run_analysis
    run_analysis("configs/active_learning/analysis_v1.yaml", DATA_ROOT, RUNS)

Reads <runs> (every run.json, picks, CVAT drafts and corrections, labeling time) and the golden A
boxes golden_dets.predict_golden saved; writes <runs>/analysis/:
    sanity.csv          re-predicted seed-0 scores next to each run.json's (must match, or it stops)
    results.csv         one row per run: golden A scores, clean and damaged. SAM 3-valid mAP is a
                        labeled sanity column only, never used in a comparison or a figure
    seeds_summary.csv   mean and range over training seeds, per strategy and budget (0 = plain COCO)
    bootstrap.csv       paired bootstrap over golden A frames (= clips), every comparison, budget;
                        `role` primary (config's primary_comparison: each strategy and the control
                        minus random, 60 frames, clean) on top, everything else secondary
    labeling_cost.csv   human minutes per strategy and round, cumulative; and the human total
    picks_frames.csv    every picked frame: boxes, small boxes, site, edits against the SAM 3 draft
    picks_summary.csv   the same per strategy and round
    figures/*.png       mAP vs corrected frames, mAP vs labeling minutes, per-class AP at the end
    analysis.json       commit, configs, bootstrap settings, golden A hash and size

Bootstrap: frames are redrawn with replacement `resamples` times (seeded); each model's mAP is
recomputed on every redraw with the SAME draws for all models (evaluation/team1/detection_map.py
ClassMatches, COCO's AP), and the 95% interval is the percentile interval of the differences. Only
seed 0 has weights, so the interval is seed 0's. A difference is "convincing" only if it has the
same sign in every training seed (from the saved scores) AND its interval excludes 0.
"""

from __future__ import annotations

import csv
import json
import warnings
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.team1.detection_map import ClassMatches
from perception.active_learning.golden_dets import (
    COCO_MODEL,
    PICTURES,
    configs,
    detections_path,
    labels_sha,
    model_list,
)
from perception.active_learning.rounds import CONTROL, read_picks, round_dir, run_dir, site_of
from perception.active_learning.score_golden import ANNOTATIONS
from perception.detector.train import git_commit

HUMAN = "human (all jobs)"
SAM3_COLUMN = "sam3_valid_mAP_SANITY_ONLY"


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


def names(exp: dict[str, Any]) -> list[str]:
    """The trained lines: every strategy and the control."""
    return [*exp["strategies"], CONTROL]


# --- sanity check --------------------------------------------------------------------------------


def sanity_rows(
    recomputed: dict[tuple[str, str], dict[str, Any]],
    saved: dict[tuple[str, str], dict[str, Any]],
    tolerance: float,
) -> list[dict[str, Any]]:
    """Every score both have (per class and "all"): saved, recomputed, and whether they match."""
    rows = []
    for key, mine in recomputed.items():
        for group, metrics in saved[key].items():
            for metric, value in metrics.items():
                again = mine.get(group, {}).get(metric)
                if value is None and again is None:
                    continue
                ok = value is not None and again is not None and abs(again - value) <= tolerance
                rows.append({"model": key[0], "pictures": key[1], "class": group})
                rows[-1] |= {"metric": metric, "saved": value, "recomputed": again, "ok": ok}
    return rows


def check_sanity(rows: list[dict[str, Any]]) -> None:
    if bad := [r for r in rows if not r["ok"]]:
        where = sorted({f"{r['model']}, {r['pictures']}" for r in bad})
        raise ValueError(
            f"re-predicted golden A does not reproduce the saved scores for: {where} "
            f"(e.g. {bad[0]}); see sanity.csv. Wrong weights, or the scoring changed."
        )


def sanity_check(
    recomputed: dict[tuple[str, str], dict[str, Any]],
    saved: dict[tuple[str, str], dict[str, Any]],
    tolerance: float,
) -> list[dict[str, Any]]:
    """sanity_rows, or ValueError naming every model whose scores do not match."""
    rows = sanity_rows(recomputed, saved, tolerance)
    check_sanity(rows)
    return rows


def saved_summary(run: dict[str, Any], pictures: str) -> dict[str, Any]:
    scores = run["scores"]
    return (scores.get("fine_tuned") or scores["ready_made"])[pictures]


# --- results and seeds ---------------------------------------------------------------------------


def sam3_valid_last(metrics_csv: Path) -> float | None:
    """Last SAM 3-valid mAP RF-DETR logged (monitoring only)."""
    if not metrics_csv.exists():
        return None
    with open(metrics_csv, newline="") as f:
        values = [r["val/mAP_50_95"] for r in csv.DictReader(f) if r.get("val/mAP_50_95")]
    return float(values[-1]) if values else None


def all_runs(exp: dict[str, Any], runs: Path) -> list[tuple[Path, dict[str, Any]]]:
    """(folder, run.json) of plain COCO, then every round, strategy/control and seed."""
    folders = [runs / COCO_MODEL]
    for k in range(1, exp["rounds"] + 1):
        for name in names(exp):
            folders += [run_dir(runs, k, name, s) for s in exp["training"]["seeds"]]
    if missing := [str(f / "run.json") for f in folders if not (f / "run.json").exists()]:
        raise FileNotFoundError(f"runs not finished: {missing}")
    return [(f, json.loads((f / "run.json").read_text())) for f in folders]


def results_table(exp: dict[str, Any], runs: str | Path) -> list[dict[str, Any]]:
    rows = []
    for folder, run in all_runs(exp, Path(runs)):
        coco = folder.name == COCO_MODEL
        row = {
            "round": 0 if coco else run["round"],
            "strategy": "coco" if coco else run["strategy"],
        }
        row |= {"seed": "" if coco else run["seed"], "frames": 0 if coco else run["frames_labeled"]}
        row["labels"] = "none" if coco else run.get("labels", "")
        for pictures in PICTURES:
            s = saved_summary(run, pictures)
            row[f"{pictures}_mAP"] = s["all"]["AP"]
            row[f"{pictures}_AP50"] = s["all"]["AP50"]
            row[f"{pictures}_AP_small"] = s["all"]["AP_small"]
            for c in exp["classes"]:
                row[f"{pictures}_AP_{c}"] = (s.get(c) or {}).get("AP")
        row[SAM3_COLUMN] = None if coco else sam3_valid_last(folder / "metrics.csv")
        rows.append(row)
    return rows


def seed_summary(
    rows: list[dict[str, Any]],
    exp: dict[str, Any],
    pictures: list[str] | tuple[str, ...] = PICTURES,
) -> list[dict[str, Any]]:
    """Mean, min and max over seeds per strategy and budget; budget 0 = plain COCO, every line."""
    coco = next(r for r in rows if r["strategy"] == "coco")
    out = []
    for name in names(exp):
        for k in range(exp["rounds"] + 1):
            mine = (
                [coco] if k == 0 else [r for r in rows if r["strategy"] == name and r["round"] == k]
            )
            row = {"strategy": name, "round": k, "frames": mine[0]["frames"], "n_seeds": len(mine)}
            for p in pictures:
                v = [r[f"{p}_mAP"] for r in mine]
                row |= {f"{p}_mean": float(np.mean(v)), f"{p}_min": min(v), f"{p}_max": max(v)}
            out.append(row)
    return out


# --- paired bootstrap ----------------------------------------------------------------------------


def resample_weights(frames: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, frames): how often each golden A frame is drawn in each redraw."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(frames, size=(resamples, frames))
    return np.stack([np.bincount(d, minlength=frames) for d in draws])


def map_draws(matches: list[ClassMatches], weights: np.ndarray) -> np.ndarray:
    """mAP (mean over classes with labels in the redraw) for every row of weights."""
    per_class = np.array([[m.ap(w) for m in matches] for w in weights])
    with warnings.catch_warnings():  # a redraw without any label: NaN, not a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_class, axis=1)


def comparisons(
    exp: dict[str, Any],
    boot: dict[str, Any],
    rows: list[dict[str, Any]],
    matches: dict[tuple[str, str], list[ClassMatches]],
    pictures: list[str] | tuple[str, ...] = PICTURES,
) -> list[dict[str, Any]]:
    """Each strategy - random, control - random, each model - COCO; every round and pictures."""
    base = exp["control_frames"]
    frames = {len(m[0].labels) for m in matches.values()}
    if len(frames) != 1:
        raise ValueError(f"models were scored on different golden A sizes: {frames}")
    n = frames.pop()
    weights = resample_weights(n, boot["resamples"], boot["seed"])
    ones = np.ones((1, n))
    tail = (1 - boot["level"]) / 2 * 100
    draws: dict[tuple[str, str], np.ndarray] = {}

    def draw(model: str, p: str) -> np.ndarray:
        if (model, p) not in draws:
            draws[model, p] = map_draws(matches[model, p], weights)
        return draws[model, p]

    seeds = exp["training"]["seeds"]
    coco = next(r for r in rows if r["strategy"] == "coco")
    out = []
    for p in pictures:
        for k in range(1, exp["rounds"] + 1):
            pairs = [(s, base) for s in exp["strategies"] if s != base] + [(CONTROL, base)]
            pairs += [(s, "coco") for s in names(exp)]
            for a, b in pairs:
                ma = f"round_{k}-{a}"
                mb = COCO_MODEL if b == "coco" else f"round_{k}-{b}"
                diff = draw(ma, p) - draw(mb, p)
                point = float(
                    map_draws(matches[ma, p], ones)[0] - map_draws(matches[mb, p], ones)[0]
                )
                low, high = np.percentile(diff, [tail, 100 - tail])
                per_seed = {}
                for s in seeds:
                    ra = next(
                        r for r in rows if r["strategy"] == a and r["round"] == k and r["seed"] == s
                    )
                    rb = (
                        coco
                        if b == "coco"
                        else next(
                            r
                            for r in rows
                            if r["strategy"] == b and r["round"] == k and r["seed"] == s
                        )
                    )
                    per_seed[s] = round(ra[f"{p}_mAP"] - rb[f"{p}_mAP"], 4)
                signs = {np.sign(v) for v in per_seed.values()}
                same = len(signs) == 1 and 0 not in signs
                excludes = bool(low > 0 or high < 0)
                row = {
                    "pictures": p,
                    "round": k,
                    "frames": next(
                        r["frames"] for r in rows if r["strategy"] == a and r["round"] == k
                    ),
                }
                row |= {"comparison": f"{a} - {b}", "model_a": ma, "model_b": mb}
                row |= {
                    "point": round(point, 4),
                    "low": round(float(low), 4),
                    "high": round(float(high), 4),
                }
                row |= {f"diff_seed_{s}": v for s, v in per_seed.items()}
                row |= {"same_sign_all_seeds": same, "interval_excludes_0": excludes}
                # Same sign in every seed, and an interval on that same side of 0.
                row["convincing"] = bool(same and excludes and (low > 0) == (signs == {1.0}))
                row |= {"resamples": boot["resamples"], "bootstrap_seed": boot["seed"]}
                row |= {
                    "level": boot["level"],
                    "frames_golden": n,
                    "interval_from": f"seed {seeds[0]}",
                }
                out.append(row)
    return out


def mark_roles(
    comp: list[dict[str, Any]], exp: dict[str, Any], pictures: str, definition: dict[str, Any]
) -> list[dict[str, Any]]:
    """`role` first: primary = each strategy and the control minus the baseline, at the primary
    budget and pictures; everything else secondary. Primary rows come first. Stops unless every
    primary comparison is there exactly once."""
    base = definition["baseline"]
    want = {f"{s} - {base}" for s in names(exp) if s != base}
    out = []
    for r in comp:
        primary = r["pictures"] == pictures and r["frames"] == definition["frames"]
        primary = primary and r["comparison"] in want
        out.append({"role": "primary" if primary else "secondary"} | r)
    got = sorted(r["comparison"] for r in out if r["role"] == "primary")
    if got != sorted(want):
        raise ValueError(
            f"primary comparison ({pictures}, {definition['frames']} frames, minus {base}): "
            f"expected {sorted(want)}, found {got}. Check primary_comparison in the analysis "
            "config."
        )
    return sorted(out, key=lambda r: r["role"] != "primary")


# --- labeling cost -------------------------------------------------------------------------------


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def labeling_cost(exp: dict[str, Any], runs: str | Path) -> list[dict[str, Any]]:
    """Minutes per strategy and round (a shared or reused frame counts for every strategy that
    picked it, with its original minutes), cumulative; the control costs 0 (raw SAM 3 labels);
    `human (all jobs)` counts each labeled frame once."""
    runs = Path(runs)
    out, total, seen = [], Counter(), {s: set() for s in exp["strategies"]}
    for k in range(1, exp["rounds"] + 1):
        folder = round_dir(runs, k)
        log = read_csv(folder / "labeling_time.csv")
        human = sum(float(r["minutes"]) for r in log if not r["reused_from_round"])
        saved = json.loads((folder / "labeling_time.json").read_text())["human_minutes"]
        if abs(human - saved) > 1e-3:
            raise ValueError(
                f"{folder.name}: labeling_time.csv sums to {human} min, "
                f"labeling_time.json says {saved}"
            )
        picks = read_picks(folder)
        for s in exp["strategies"]:
            mine = [r for r in log if s in r["strategies"].split(";")]
            seen[s] |= {r["frame"] for r in picks if r["strategy"] == s}
            minutes = sum(float(r["minutes"]) for r in mine)
            total[s] += minutes
            row = {"round": k, "strategy": s, "frames": len(mine), "minutes": round(minutes, 4)}
            row["shared_frames"] = sum(len(r["strategies"].split(";")) > 1 for r in mine)
            row["reused_frames"] = sum(bool(r["reused_from_round"]) for r in mine)
            row |= {"frames_cumulative": len(seen[s]), "minutes_cumulative": round(total[s], 4)}
            out.append(row)
        out.append({"round": k, "strategy": CONTROL, "frames": exp.get("frames_per_round", "")})
        out[-1] |= {"minutes": 0.0, "minutes_cumulative": 0.0}
        total[HUMAN] += human
        out.append(
            {"round": k, "strategy": HUMAN, "frames": sum(not r["reused_from_round"] for r in log)}
        )
        out[-1] |= {"minutes": round(human, 4), "minutes_cumulative": round(total[HUMAN], 4)}
    return out


# --- what each strategy picked -------------------------------------------------------------------


def boxes_of(coco: dict[str, Any], rename: Callable[[str], str] = str) -> dict[str, list]:
    """{frame: [(class, [x, y, w, h])]}; every image listed, even without boxes."""
    cls = {c["id"]: c["name"] for c in coco["categories"]}
    name = {i["id"]: rename(i["file_name"]) for i in coco["images"]}
    out: dict[str, list] = {n: [] for n in name.values()}
    for a in coco["annotations"]:
        out[name[a["image_id"]]].append((cls[a["category_id"]], [float(v) for v in a["bbox"]]))
    return out


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    h = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = w * h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def edit_counts(
    drafts: list, corrected: list, match_iou: float, resized_below: float
) -> dict[str, int]:
    """SAM 3 drafts vs the corrected boxes: greedy one-to-one matching by IoU (any class). A match
    of the same class is kept (resized if IoU < resized_below), of another class relabeled;
    unmatched drafts were deleted, unmatched corrected boxes added."""
    pairs = sorted(
        ((iou(d[1], c[1]), i, j) for i, d in enumerate(drafts) for j, c in enumerate(corrected)),
        reverse=True,
    )
    used_d, used_c = set(), set()
    out = {"drafts": len(drafts), "kept": 0, "resized": 0, "relabeled": 0, "deleted": 0, "added": 0}
    for value, i, j in pairs:
        if value < match_iou or i in used_d or j in used_c:
            continue
        used_d.add(i)
        used_c.add(j)
        if drafts[i][0] == corrected[j][0]:
            out["kept"] += 1
            out["resized"] += value < resized_below
        else:
            out["relabeled"] += 1
    out["deleted"] = len(drafts) - len(used_d)
    out["added"] = len(corrected) - len(used_c)
    return out


def pick_stats(
    exp: dict[str, Any], acfg: dict[str, Any], runs: str | Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(one row per picked frame, one row per strategy and round)."""
    runs = Path(runs)
    corrected: dict[str, list] = {}
    drafts: dict[str, list] = {}
    minutes: dict[tuple[int, str], float] = {}
    for k in range(1, exp["rounds"] + 1):
        folder = round_dir(runs, k)
        corrected |= boxes_of(json.loads((folder / "corrections.json").read_text()))
        manifest = {r["cvat_name"]: r["frame"] for r in read_csv(folder / "cvat/manifest.csv")}
        for job in sorted({r["job"] for r in read_csv(folder / "cvat/manifest.csv")}):
            coco = json.loads((folder / "cvat" / job / "prelabels_coco.json").read_text())
            drafts |= boxes_of(coco, manifest.__getitem__)
        for r in read_csv(folder / "labeling_time.csv"):
            minutes[k, r["frame"]] = float(r["minutes"])
    small, e = acfg["small_area"], acfg["edits"]
    frames, summary = [], []
    for k in range(1, exp["rounds"] + 1):
        picks = read_picks(round_dir(runs, k))
        for s in exp["strategies"]:
            mine = []
            for p in (r for r in picks if r["strategy"] == s):
                f = p["frame"]
                if f not in corrected or f not in drafts:
                    raise ValueError(f"round {k}, {s}: no correction or draft for {f}")
                boxes = corrected[f]
                row = {"round": k, "strategy": s, "frame": f, "site": site_of(f)}
                row |= {"job": p["job"], "reused": p["job"] == "reused"}
                row["shared"] = sum(r["frame"] == f for r in picks) > 1
                row |= {
                    "boxes": len(boxes),
                    "small_boxes": sum(b[2] * b[3] < small for _, b in boxes),
                }
                row |= {f"boxes_{c}": sum(n == c for n, _ in boxes) for c in exp["classes"]}
                row |= edit_counts(drafts[f], boxes, e["match_iou"], e["resized_below"])
                row["minutes"] = minutes[k, f]
                mine.append(row)
            frames += mine
            n = len(mine)
            total = sum(r["boxes"] for r in mine)
            row = {"round": k, "strategy": s, "frames": n, "boxes": total}
            row["boxes_per_frame"] = round(total / n, 4) if n else None
            row |= {f"boxes_{c}": sum(r[f"boxes_{c}"] for r in mine) for c in exp["classes"]}
            row["small_share"] = (
                round(sum(r["small_boxes"] for r in mine) / total, 4) if total else None
            )
            row["empty_frames"] = sum(r["boxes"] == 0 for r in mine)
            sites = Counter(r["site"] for r in mine)
            row |= {
                "n_sites": len(sites),
                "sites": ";".join(f"{x}:{sites[x]}" for x in sorted(sites)),
            }
            row |= {"shared_frames": sum(r["shared"] for r in mine)}
            row["reused_frames"] = sum(r["reused"] for r in mine)
            for key in ("drafts", "kept", "resized", "relabeled", "deleted", "added"):
                row[key] = sum(r[key] for r in mine)
            row["minutes"] = round(sum(r["minutes"] for r in mine), 4)
            row["minutes_per_frame"] = round(row["minutes"] / n, 4) if n else None
            summary.append(row)
    return frames, summary


# --- everything ----------------------------------------------------------------------------------


def run_analysis(
    analysis_config: str | Path,
    data_root: str | Path,
    runs: str | Path,
    evaluate_fn: Callable[[Path, list], dict[str, Any]] | None = None,
    plot: bool = True,
) -> dict[str, Any]:
    """Every table and figure into <runs>/analysis/. Stops on a sanity-check failure."""
    if evaluate_fn is None:
        from perception.active_learning.golden_dets import evaluate_dets as evaluate_fn
    acfg, exp, golden = configs(analysis_config)
    runs = Path(runs)
    out = runs / "analysis"
    gt = Path(data_root) / golden["dataset"] / golden["split"] / ANNOTATIONS
    sha = labels_sha(gt)
    models = model_list(exp, runs)
    pictures = list(acfg["pictures"])
    files = {
        (m["model"], p): detections_path(runs, m["model"], p) for m in models for p in pictures
    }
    if missing := [str(f) for f in files.values() if not f.exists()]:
        raise FileNotFoundError(
            f"golden A detections missing (run predict_golden first): {missing}"
        )

    rows = results_table(exp, runs)
    changed = sorted(
        str(f / "run.json")
        for f, run in all_runs(exp, runs)
        if run["scores"].get("labels_sha256") not in (None, sha)
    )
    if changed:
        raise ValueError(f"golden A changed since these runs were scored ({sha}): {changed[:3]}")

    matches, recomputed, saved = {}, {}, {}
    for m in models:
        run = json.loads(m["run_json"].read_text())
        for p in pictures:
            ev = evaluate_fn(gt, json.loads(files[m["model"], p].read_text())["results"])
            matches[m["model"], p] = ev["matches"]
            recomputed[m["model"], p] = ev["summary"]
            saved[m["model"], p] = saved_summary(run, p)
    sanity = sanity_rows(recomputed, saved, acfg["sanity_tolerance"])
    write_rows(out / "sanity.csv", sanity)  # written first: on a failure, look at it
    check_sanity(sanity)

    write_rows(out / "results.csv", rows)
    write_rows(out / "seeds_summary.csv", seed_summary(rows, exp, pictures))
    boot = dict(acfg["bootstrap"])
    comp = comparisons(exp, boot, rows, matches, pictures)
    comp = mark_roles(comp, exp, acfg["primary"], acfg["primary_comparison"])
    primary = [
        {k: r[k] for k in ("comparison", "point", "low", "high", "convincing")}
        for r in comp
        if r["role"] == "primary"
    ]
    write_rows(out / "bootstrap.csv", comp)
    cost = labeling_cost(exp, runs)
    write_rows(out / "labeling_cost.csv", cost)
    frames, summary = pick_stats(exp, acfg, runs)
    write_rows(out / "picks_frames.csv", frames)
    write_rows(out / "picks_summary.csv", summary)
    info = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    info |= {"analysis_config": acfg, "experiment_config": exp, "golden": golden}
    info |= {"bootstrap": boot, "golden_labels_sha256": sha}
    info["primary_comparison"] = acfg["primary_comparison"] | {"pictures": acfg["primary"]}
    info["primary_results"] = primary
    info["golden_frames"] = len(next(iter(matches.values()))[0].labels)
    info["interval_from_seed"] = exp["training"]["seeds"][0]
    (out / "analysis.json").write_text(json.dumps(info, indent=2) + "\n")
    if plot:
        from perception.active_learning.figures import write_figures

        write_figures(out / "figures", exp, acfg, seed_summary(rows, exp, pictures), cost, rows)
    return {
        "folder": str(out),
        "comparisons": len(comp),
        "convincing": sum(r["convincing"] for r in comp),
        "primary": primary,
    }
