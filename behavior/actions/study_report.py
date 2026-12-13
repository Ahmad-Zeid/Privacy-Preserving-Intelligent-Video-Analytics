"""Checks and report figures for a finished window study, from its own output files (val only).

`verify_runs` recomputes every reported val number of a run from its `val_probs.npz` (macro-F1,
accuracy, per class, confusion matrix, per person-height bin) and compares it with the run's
`metrics.json` and `study_v2.json`; it also checks the files themselves (one row per val window,
probabilities that sum to 1, the same windows and labels in every run, no test scores).

`figures` draws the report figures from the runs' `study_v2.json` files.
Folder layout: one subfolder per run (W32-s0, W32-crop-s1, ...), as the study writes it on Drive.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from behavior.actions.metrics import by_group, confusion, macro_f1, per_class_accuracy

RUN = re.compile(r"^W(?P<frames>\d+)(?:-(?P<variant>[a-z]+))?-s(?P<seed>\d+)$")
CONDITIONS = ["original", "pad_full", "central_k", "freeze"]
# categorical slots 1-2 of the dataviz reference palette (validated: CVD dE 26.6); orange is
# below 3:1 on white, so every series also has its own marker and a legend or direct label
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def parse_run(name: str) -> dict | None:
    m = RUN.match(name)
    if not m:
        return None
    return {"frames": int(m["frames"]), "variant": m["variant"] or "base", "seed": int(m["seed"])}


def runs(study_dir: str | Path) -> dict[str, dict]:
    out = {}
    for d in sorted(Path(study_dir).iterdir()):
        info = parse_run(d.name) if d.is_dir() else None
        if info and (d / "study_v2.json").exists():
            out[d.name] = {**info, "dir": d, "study": json.loads((d / "study_v2.json").read_text())}
    return out


def _close(a, b, tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def verify_run(run_dir: str | Path, tol: float = 1e-6) -> dict:
    """Recompute the run's reported val metrics from val_probs.npz; list every mismatch."""
    d = Path(run_dir)
    z = np.load(d / "val_probs.npz", allow_pickle=False)
    m = json.loads((d / "metrics.json").read_text())
    s = json.loads((d / "study_v2.json").read_text()) if (d / "study_v2.json").exists() else None
    classes = [str(c) for c in z["classes"]]
    y, p, empty = z["labels"], z["probs"], z["empty"]
    pred = np.where(empty, -1, p.argmax(1))
    k = len(classes)
    bad = []
    v = m["val"]
    got = {
        "n": len(y),
        "macro_f1": macro_f1(y, pred, k),
        "accuracy": float((y == pred).mean()),
        "n_empty_abstained": int(empty.sum()),
    }
    for key, val in got.items():
        if not _close(val, v[key], tol):
            bad.append(f"{key}: npz {val} vs metrics.json {v[key]}")
    pca = per_class_accuracy(y, pred, classes)
    bad += [
        f"per_class {c}" for c in classes if not _close(pca[c], v["per_class_accuracy"][c], tol)
    ]
    if confusion(y, pred, k).tolist() != v["confusion_matrix"]:
        bad.append("confusion_matrix")
    heights = [str(h) for h in z["height_bins"]]
    for g, r in by_group(y, pred, heights, classes).items():
        ref = v["by_person_height"].get(g, {})
        if r["n"] != ref.get("n") or not _close(r["macro_f1"], ref.get("macro_f1"), tol):
            bad.append(f"by_person_height {g}")
    if s is not None:
        o = s["conditions"]["original"]
        if (
            not _close(o["macro_f1"], got["macro_f1"], tol)
            or o["confusion_matrix"] != v["confusion_matrix"]
        ):
            bad.append("study_v2.json original differs from val_probs.npz")
        if s["best_epoch"] != m["best_epoch"]:
            bad.append("best_epoch differs between metrics.json and study_v2.json")
    rows = p.sum(1)
    if not np.allclose(rows[~empty], 1, atol=1e-4) or not np.isfinite(p).all():
        bad.append("probabilities do not sum to 1")
    if len(set(z["sample_ids"].tolist())) != len(y):
        bad.append("duplicate sample_ids")
    if m.get("eval_test") or m.get("test") or (d / "test_probs.npz").exists():
        bad.append("test was scored")
    return {
        "run": d.name,
        "ok": not bad,
        "problems": bad,
        "macro_f1": got["macro_f1"],
        "best_epoch": m["best_epoch"],
        "commit": m.get("commit"),
        "seed": m.get("seed"),
        "ids": z["sample_ids"].tolist(),
        "labels": y.tolist(),
    }


def verify_runs(run_dirs: list[str | Path], tol: float = 1e-6) -> dict:
    """verify_run for each, plus: every run scored the same windows with the same labels."""
    res = [verify_run(r, tol) for r in run_dirs]
    same = all(r["ids"] == res[0]["ids"] and r["labels"] == res[0]["labels"] for r in res)
    for r in res:
        r.pop("ids"), r.pop("labels")
    return {"ok": same and all(r["ok"] for r in res), "same_windows_and_labels": same, "runs": res}


def summary(study_dir: str | Path) -> dict:
    """Per configuration and condition: macro-F1 of each seed, mean and SD."""
    out: dict = {}
    for r in runs(study_dir).values():
        cfg = f"W{r['frames']} {r['variant']}"
        for c in CONDITIONS:
            f1 = r["study"]["conditions"][c]["macro_f1"]
            out.setdefault(cfg, {}).setdefault(c, {})[r["seed"]] = f1
    for cfg in out.values():
        for c, seeds in cfg.items():
            v = np.array(list(seeds.values()))
            cfg[c] = {"seeds": seeds, "mean": float(v.mean()),
                      "sd": float(v.std(ddof=1)) if len(v) > 1 else None}  # fmt: skip
    return out


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.set_axisbelow(True)


def figures(study_dir: str | Path, out_dir: str | Path, selected: str = "W32 base") -> list[Path]:
    """Four PNG figures for the report (val only); returns their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    R, S = runs(study_dir), summary(study_dir)
    order = sorted(S, key=lambda c: (int(c.split()[0][1:]), c.split()[1]))
    paths = []

    def save(fig, name):
        fig.savefig(out_dir / name, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(out_dir / name)

    # 1. configurations: original vs full windows, every seed shown, mean as a tick
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, (cond, col, mk, lab) in enumerate(
        (("original", BLUE, "o", "annotated windows (selection)"),
         ("pad_full", ORANGE, "s", "full windows (deployment proxy)"))):  # fmt: skip
        for i, cfg in enumerate(order):
            x = i + (j - 0.5) * 0.28
            seeds = S[cfg][cond]["seeds"]
            ax.scatter([x] * len(seeds), list(seeds.values()), s=26, color=col, marker=mk,
                       edgecolor="white", linewidth=0.8, zorder=3,
                       label=lab if i == 0 else None)  # fmt: skip
            ax.plot([x - 0.1, x + 0.1], [S[cfg][cond]["mean"]] * 2, color=INK, lw=1.5, zorder=4)
    ax.set_xticks(range(len(order)), [c + (" ★" if c == selected else "") for c in order])
    ax.set_ylabel("val macro-F1", color=INK)
    ax.set_ylim(0, 0.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Window length and crop thinning: dots = seeds, bar = mean (★ selected)",
                 fontsize=10, color=INK, loc="left")  # fmt: skip
    _style(ax)
    save(fig, "p1_fig1_configurations.png")

    sel = [r for r in R.values() if f"W{r['frames']} {r['variant']}" == selected]
    classes = list(sel[0]["study"]["conditions"]["original"]["per_class_accuracy"])

    # 2. per class: selected model, annotated vs full windows (mean ± SD over seeds)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(classes))
    series = (("original", BLUE, "annotated windows"), ("pad_full", ORANGE, "full windows"))
    for j, (cond, col, lab) in enumerate(series):
        a = np.array([[r["study"]["conditions"][cond]["per_class_accuracy"][c] for c in classes]
                      for r in sel])  # fmt: skip
        ax.barh(y + (0.5 - j) * 0.38, a.mean(0), height=0.36, color=col, label=lab,
                xerr=a.std(0, ddof=1), error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2},
                edgecolor="white", linewidth=1)  # fmt: skip
        sd = a.std(0, ddof=1)
        for yi, v, e in zip(y + (0.5 - j) * 0.38, a.mean(0), sd, strict=True):
            ax.text(v + e + 0.02, yi, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, classes)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("val accuracy (mean ± SD, 3 seeds)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"{selected}: per-class accuracy collapses for short actions on full windows",
                 fontsize=10, color=INK, loc="left")  # fmt: skip
    _style(ax)
    save(fig, "p1_fig2_full_windows_per_class.png")

    # 3. person height: macro-F1 per bin, selected model
    bins = ["<50", "50-100", "100-200", ">=200"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for cond, col, mk, lab in (("original", BLUE, "o", "annotated windows"),
                               ("pad_full", ORANGE, "s", "full windows")):  # fmt: skip
        a = np.array([[r["study"]["conditions"][cond]["by_person_height"][b]["macro_f1"]
                       for b in bins] for r in sel])  # fmt: skip
        ax.errorbar(range(4), a.mean(0), yerr=a.std(0, ddof=1), color=col, marker=mk, ms=7,
                    lw=2, capsize=3, label=lab, mec="white", mew=1)  # fmt: skip
    hb = sel[0]["study"]["conditions"]["original"]["by_person_height"]
    ax.set_xticks(range(4), [f"{b} px\nn={hb[b]['n']}" for b in bins])
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("val macro-F1 (mean ± SD)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"{selected}: accuracy by person height (bins fixed on train)", fontsize=10,
                 color=INK, loc="left")  # fmt: skip
    _style(ax)
    save(fig, "p1_fig3_person_height.png")

    # 4. crop minus base, paired by seed, per condition (exploratory, 2 seeds)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for j, (fr, col, mk) in enumerate(((16, BLUE, "o"), (32, ORANGE, "s"))):
        for i, cond in enumerate(CONDITIONS):
            base, crop = S.get(f"W{fr} base"), S.get(f"W{fr} crop")
            if not (base and crop):
                continue
            d = [crop[cond]["seeds"][s] - base[cond]["seeds"][s]
                 for s in crop[cond]["seeds"] if s in base[cond]["seeds"]]  # fmt: skip
            ax.scatter([i + (j - 0.5) * 0.25] * len(d), d, color=col, marker=mk, s=30,
                       edgecolor="white", linewidth=0.8, zorder=3,
                       label=f"W{fr}" if i == 0 else None)  # fmt: skip
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(4), ["annotated", "full (pad_full)", "central only", "frozen pose"])
    ax.set_ylabel("Δ macro-F1, crop − base", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper right", title="window", title_fontsize=8)
    ax.set_title("Crop thinning vs no thinning, paired by seed (exploratory, seeds 0–1)",
                 fontsize=10, color=INK, loc="left")  # fmt: skip
    _style(ax)
    save(fig, "p1_fig4_crop_tradeoff.png")
    return paths
