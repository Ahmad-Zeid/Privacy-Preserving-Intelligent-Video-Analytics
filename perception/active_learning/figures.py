"""Figures of the active-learning analysis (P2): golden A only, PNG for the paper and poster.

    write_figures(folder, exp, acfg, seeds_summary_rows, labeling_cost_rows, results_rows)

map_vs_frames_<pictures>.png   mAP vs training frames: one line per strategy and the control
                               (mean of the training seeds, bars = min-max), plain COCO dashed
map_vs_minutes_<primary>.png   mAP vs cumulative human labeling minutes (the control costs none)
per_class_ap_final_<primary>.png  per-class AP after the last round, COCO next to every line
Each line keeps one colour and one marker in every figure. The numbers are in the CSV tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from perception.active_learning.rounds import CONTROL

# Categorical slots 1-4 of the dataviz reference palette (light), in a fixed order by line name.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
COCO_COLOR = "#8c8c8c"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {
    "random": "random",
    "least_confident": "least confident",
    "disagreement": "SAM 3 vs RF-DETR disagreement",
    CONTROL: "control (random frames, raw SAM 3 labels)",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax) -> None:
    """Below the plot, so it never covers a line or a bar."""
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))


def _lines(exp: dict[str, Any]) -> list[str]:
    return [*exp["strategies"], CONTROL]


def _num(v: Any) -> float:
    return float("nan") if v is None or v == "" else float(v)


def map_vs_x(
    path: Path,
    exp: dict[str, Any],
    summary: list[dict[str, Any]],
    pictures: str,
    x_of: dict[str, list[float]] | None,
    xlabel: str,
    title: str,
    skip: tuple[str, ...] = (),
) -> None:
    """One line per strategy over rounds 1..R at x (frames by default), COCO dashed."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    coco = next(r for r in summary if r["round"] == 0)[f"{pictures}_mean"]
    ax.axhline(
        coco, color=COCO_COLOR, linestyle="--", linewidth=1.5, label="plain COCO (no labels)"
    )
    shown = [n for n in _lines(exp) if n not in skip]
    for i, name in enumerate(_lines(exp)):
        if name in skip:
            continue
        mine = sorted(
            (r for r in summary if r["strategy"] == name and r["round"] > 0),
            key=lambda r: r["round"],
        )
        x = np.array(x_of[name] if x_of else [r["frames"] for r in mine], float)
        if not x_of:
            x = x + (shown.index(name) - (len(shown) - 1) / 2) * 0.8  # dodge so bars don't overlap
        y = np.array([r[f"{pictures}_mean"] for r in mine])
        err = [y - [r[f"{pictures}_min"] for r in mine], [r[f"{pictures}_max"] for r in mine] - y]
        ax.errorbar(
            x,
            y,
            yerr=err,
            color=COLORS[i],
            marker=MARKERS[i],
            markersize=7,
            linewidth=2,
            capsize=3,
            markeredgecolor="white",
            markeredgewidth=1,
            label=LABEL.get(name, name),
        )
    _style(ax, title, xlabel, f"golden A mAP@[.5:.95], {pictures} pictures")
    if not x_of:
        ax.set_xticks([0] + sorted({r["frames"] for r in summary if r["round"] > 0}))
    _legend(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def per_class_final(
    path: Path, exp: dict[str, Any], rows: list[dict[str, Any]], pictures: str
) -> None:
    """Grouped bars: per-class AP (and mAP) after the last round, COCO first in every group."""
    plt = _plt()
    k = exp["rounds"]
    groups = [*exp["classes"], "mAP"]
    col = {c: f"{pictures}_AP_{c}" for c in exp["classes"]} | {"mAP": f"{pictures}_mAP"}
    bars = [("coco", COCO_COLOR, [r for r in rows if r["strategy"] == "coco"])]
    for i, name in enumerate(_lines(exp)):
        bars.append(
            (name, COLORS[i], [r for r in rows if r["strategy"] == name and r["round"] == k])
        )
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    width = 0.8 / len(bars)
    for b, (name, color, mine) in enumerate(bars):
        values = np.array([[_num(r[col[g]]) for g in groups] for r in mine])
        mean = np.nanmean(values, axis=0)
        low, high = mean - np.nanmin(values, axis=0), np.nanmax(values, axis=0) - mean
        x = np.arange(len(groups)) + (b - (len(bars) - 1) / 2) * width
        ax.bar(
            x,
            mean,
            width,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label="plain COCO" if name == "coco" else LABEL.get(name, name),
        )
        if len(mine) > 1:
            ax.errorbar(x, mean, yerr=[low, high], fmt="none", ecolor=INK_2, capsize=2, linewidth=1)
    frames = next(r["frames"] for r in rows if r["round"] == k)
    _style(
        ax,
        f"Per-class AP after round {k} ({frames} frames); bars = min-max over training seeds",
        "",
        f"golden A AP@[.5:.95], {pictures} pictures",
    )
    ax.set_xticks(np.arange(len(groups)), groups)
    _legend(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_figures(
    folder: str | Path,
    exp: dict[str, Any],
    acfg: dict[str, Any],
    summary: list[dict[str, Any]],
    cost: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[Path]:
    folder, primary = Path(folder), acfg["primary"]
    seeds = len(exp["training"]["seeds"])
    out = []
    for p in acfg["pictures"]:
        out.append(folder / f"map_vs_frames_{p}.png")
        map_vs_x(
            out[-1],
            exp,
            summary,
            p,
            None,
            "frames in the training set (corrected; control: raw SAM 3 labels)",
            f"Golden A mAP vs frames: mean of {seeds} training seeds, bars = min-max",
        )
    minutes = {
        s: [
            r["minutes_cumulative"]
            for r in sorted(cost, key=lambda r: r["round"])
            if r["strategy"] == s
        ]
        for s in exp["strategies"]
    }
    out.append(folder / f"map_vs_minutes_{primary}.png")
    map_vs_x(
        out[-1],
        exp,
        summary,
        primary,
        minutes,
        "cumulative human labeling minutes (a shared or reused frame counts for each strategy)",
        "Golden A mAP vs labeling time (the control needs none: not shown)",
        skip=(CONTROL,),
    )
    out.append(folder / f"per_class_ap_final_{primary}.png")
    per_class_final(out[-1], exp, rows, primary)
    return out
