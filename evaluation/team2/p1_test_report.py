"""Consolidate P1's held-out test run with the val results it was frozen on (reads outputs only).

python -m evaluation.team2.p1_test_report --run results/p1-independent/<ts> \
    --val-compare outputs/p1-val-compare/val_compare.json \
    --val-numbers outputs/p1-final/p1_final_numbers.json \
    --out outputs/p1-test-report [--figures docs/results/figures]

Writes p1_test_numbers.json (every number in the test tables), p1_test_tables.md and, with
--figures, three charts: val vs test per model, paired differences (val vs test), test by
person height.
Nothing is re-scored: the test run (final_eval + test_compare + subset_compare) already holds the
probabilities' metrics; this file only gathers them, adds seed means and checks the run's integrity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ("keypoint", "mvitv2_s", "fused")
NAMES = {
    "keypoint": "Keypoint ST-GCN W32",
    "mvitv2_s": "RGB MViTv2-S (heads blurred)",
    "fused": "Late fusion w = 0.5",
    "qwen3_vl": "Qwen3-VL-4B zero-shot",
}
DIFFS = ("mvitv2_s_minus_keypoint", "fused_minus_mvitv2_s", "fused_minus_keypoint")
DIFF_NAMES = {
    "mvitv2_s_minus_keypoint": "RGB − keypoint",
    "fused_minus_mvitv2_s": "fusion − RGB",
    "fused_minus_keypoint": "fusion − keypoint",
}
VAL_DIFF_KEYS = {
    "mvitv2_s_minus_keypoint": "mvitv2_s_minus_keypoint",
    "fused_minus_mvitv2_s": "fused_minus_rgb_out_of_fold",
    "fused_minus_keypoint": "fused_minus_keypoint_out_of_fold",
}
HEIGHTS = ("<50", "50-100", "100-200", ">=200")
PAIR_NAMES = {"keypoint": "keypoint", "mvitv2_s": "RGB", "fused": "fusion"}
COLOURS = {"keypoint": "#0072B2", "mvitv2_s": "#D55E00", "fused": "#009E73"}


def _ms(xs) -> dict:
    a = np.asarray(xs, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a)}


def check_run(final: dict, tc: dict, qs: dict, deviation: dict | None) -> dict:
    """Integrity of the test run; raises on anything that would make the tables wrong."""
    seeds = sorted(final["seeds"])
    if sorted(tc["seeds"]) != seeds or sorted(qs["seeds"]) != seeds:
        raise ValueError("seeds differ between final.json, test_compare.json and the Qwen subset")
    for s in seeds:
        sh = tc["seeds"][s]["shared"]
        if sh["dropped"]["only_a"] or sh["dropped"]["only_b"]:
            raise ValueError(f"{s}: windows dropped when pairing keypoint and RGB on test")
        if abs(final["seeds"][s]["val_recheck_max_abs_diff"]) > final["config"]["val_recheck_atol"]:
            raise ValueError(f"{s}: val re-check outside tolerance")
        if qs["seeds"][s]["missing_from_keypoint_or_rgb"]:
            raise ValueError(f"{s}: Qwen subset windows missing")
    n = {tc["seeds"][s]["shared"]["n"] for s in seeds}
    if len(n) != 1:
        raise ValueError(f"seeds scored different test sets: {n}")
    return {
        "seeds": seeds,
        "n_test": n.pop(),
        "n_clips": tc["seeds"][seeds[0]]["shared"]["keypoint"]["n_clips"],
        "commit": final["code"],
        "official": None if deviation is None else deviation.get("official"),
        "decision_status_at_run": None
        if deviation is None
        else deviation.get("decision_status_at_run"),
        "protocol_sha256": None if deviation is None else deviation.get("protocol_sha256"),
        "frozen_fusion_weights": final["config"]["frozen_fusion_weights"],
        "val_recheck_max_abs_diff": max(
            final["seeds"][s]["val_recheck_max_abs_diff"] for s in seeds
        ),
    }


def consolidate(
    final: dict,
    tc: dict,
    qs: dict,
    val_compare: dict,
    val_numbers: dict,
    deviation: dict | None = None,
) -> dict:
    info = check_run(final, tc, qs, deviation)
    seeds = info["seeds"]
    va = val_numbers["val_actions"]
    classes = va["classes"]
    val_per_seed = {
        "keypoint": va["keypoint_macro_f1_per_seed"],
        "mvitv2_s": va["rgb_macro_f1_per_seed"],
        "fused": va["fusion_macro_f1_per_seed"],
    }
    val_pc = {
        "keypoint": va["keypoint_per_class_f1_mean"],
        "mvitv2_s": va["rgb_per_class_f1_mean"],
        "fused": va["fusion_per_class_f1_mean"],
    }
    models = {}
    for m in MODELS:
        rows = [tc["seeds"][s]["shared"][m] for s in seeds]
        models[m] = {
            "test_macro_f1": _ms([r["macro_f1"] for r in rows]),
            "test_macro_f1_per_seed": dict(zip(seeds, (r["macro_f1"] for r in rows), strict=True)),
            "test_ci_per_seed": dict(
                zip(seeds, (r["macro_f1_ci_clip_bootstrap"] for r in rows), strict=True)
            ),
            "test_accuracy": _ms([r["accuracy"] for r in rows]),
            "val_macro_f1": _ms(val_per_seed[m]),
            "test_minus_val": float(
                np.mean([r["macro_f1"] for r in rows]) - np.mean(val_per_seed[m])
            ),
            "test_per_class_f1": dict(
                zip(
                    classes,
                    np.mean([r["per_class"]["f1"] for r in rows], 0).round(4).tolist(),
                    strict=True,
                )
            ),
            "val_per_class_f1": dict(zip(classes, val_pc[m], strict=True)),
            "test_by_height": {
                h: _ms([r["by_person_height"][h]["macro_f1"] for r in rows])
                | {"n": rows[0]["by_person_height"][h]["n"]}
                for h in HEIGHTS
            },
            "test_by_site": {
                k: _ms([r["by_site"][k]["macro_f1"] for r in rows])
                | {
                    "n": rows[0]["by_site"][k]["n"],
                    "accuracy": float(np.mean([r["by_site"][k]["accuracy"] for r in rows])),
                    "classes_present": sum(
                        v > 0 for v in rows[0]["by_site"][k].get("class_support", {}).values()
                    ),
                }
                for k in rows[0]["by_site"]
            },
            "test_sensitivity": {
                k: _ms([r["golden_sensitivity"][k]["macro_f1"] for r in rows])
                | {
                    "n": rows[0]["golden_sensitivity"][k]["n"],
                    "n_clips": rows[0]["golden_sensitivity"][k]["n_clips"],
                }
                for k in rows[0]["golden_sensitivity"]
            },
            "n_abstained": sum(r["n_abstained"] for r in rows),
        }
    diffs = {}
    for d in DIFFS:
        t = [tc["seeds"][s]["shared"][d] for s in seeds]
        v = []
        for s in seeds:
            vs = val_compare["seeds"][s]["mvitv2_s"]
            v.append(vs[d] if d in vs else vs["fusion"][VAL_DIFF_KEYS[d]])
        diffs[d] = {
            "test": {
                "per_seed": dict(zip(seeds, t, strict=True)),
                "mean": float(np.mean([x["diff"] for x in t])),
                "all_ci_exclude_zero": all(x["ci"][0] > 0 or x["ci"][1] < 0 for x in t),
            },
            "val": {
                "per_seed": dict(zip(seeds, v, strict=True)),
                "mean": float(np.mean([x["diff"] for x in v])),
            },
        }
    q = {}
    for m in (*MODELS, "qwen3_vl"):
        rows = [qs["seeds"][s][m] for s in seeds]
        q[m] = {
            "test_macro_f1": _ms([r["macro_f1"] for r in rows]),
            "test_accuracy": _ms([r["accuracy"] for r in rows]),
            "ci_s0": rows[0]["macro_f1_ci_clip_bootstrap"],
        }
    q["paired"] = {
        k: qs["seeds"][seeds[0]][k]
        for k in qs["seeds"][seeds[0]]
        if k.startswith("qwen3_vl_minus_")
    }
    q["n"] = qs["n_subset"]
    q["class_counts"] = qs["subset_class_counts"]
    return {
        "run": info,
        "classes": classes,
        "models": models,
        "paired": diffs,
        "qwen_subset_test": q,
        "deliberate_clips": tc["deliberate_clips"],
        "n_golden_list_clips_in_test": tc["golden_clips"],
    }


def _f(x: float) -> str:
    return f"{x:.3f}"


def _per_seed(split: dict) -> str:
    return "; ".join(
        f"{x['diff']:+.3f} ({x['ci'][0]:.3f}–{x['ci'][1]:.3f})" for x in split["per_seed"].values()
    )


def tables(n: dict) -> str:
    seeds = n["run"]["seeds"]
    out = [
        f"# P1 held-out test results (run at `{n['run']['commit']['commit']}`)",
        "",
        f"P1 independent evaluation (official: {n['run']['official']}; decision 0010 "
        f"{n['run']['decision_status_at_run']} at run time). {n['run']['n_test']} test windows, "
        f"{n['run']['n_clips']} clips, seeds {', '.join(seeds)}. Fusion weight frozen on val: "
        f"{n['run']['frozen_fusion_weights']}. Val re-check max |Δp| "
        f"{n['run']['val_recheck_max_abs_diff']}.",
        "",
        "## Models (same windows)",
        "",
        "| Model | Val macro-F1 | Test macro-F1 | Test 95 % CI (clip bootstrap, per seed) "
        "| Test acc. | Test − val |",
        "|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = n["models"][m]
        sd = lambda x: f"{_f(x['mean'])} ± {_f(x['sd'])}" if x["sd"] > 1e-9 else _f(x["mean"])  # noqa: E731
        cis = "; ".join(f"{a:.3f}–{b:.3f}" for a, b in r["test_ci_per_seed"].values())
        if m == "mvitv2_s":
            cis = "{:.3f}–{:.3f}".format(*r["test_ci_per_seed"][seeds[0]])
        out.append(
            f"| {NAMES[m]} | {sd(r['val_macro_f1'])} | {sd(r['test_macro_f1'])} | {cis} | "
            f"{_f(r['test_accuracy']['mean'])} | {r['test_minus_val']:+.3f} |"
        )
    out += [
        "",
        "## Paired differences (macro-F1, paired clip bootstrap, 95 %)",
        "",
        "| Contrast | Val (per seed) | Test (per seed) | Test CIs all exclude 0 |",
        "|---|---|---|---|",
    ]
    for d in DIFFS:
        p = n["paired"][d]
        out.append(
            f"| {DIFF_NAMES[d]} | {_per_seed(p['val'])} | {_per_seed(p['test'])} | "
            f"{'yes' if p['test']['all_ci_exclude_zero'] else 'no'} |"
        )
    out += [
        "",
        "## Per class, test F1 (mean over seeds; val in brackets)",
        "",
        "| Class | " + " | ".join(NAMES[m] for m in MODELS) + " |",
        "|---|---|---|---|",
    ]
    for c in n["classes"]:
        out.append(
            f"| {c} | "
            + " | ".join(
                f"{n['models'][m]['test_per_class_f1'][c]:.3f} "
                f"({n['models'][m]['val_per_class_f1'][c]:.3f})"
                for m in MODELS
            )
            + " |"
        )
    out += [
        "",
        "## Test by person height (macro-F1, mean over seeds)",
        "",
        "| Height | n | " + " | ".join(NAMES[m] for m in MODELS) + " | RGB − keypoint |",
        "|---|---|---|---|---|---|",
    ]
    for h in HEIGHTS:
        v = {m: n["models"][m]["test_by_height"][h]["mean"] for m in MODELS}
        out.append(
            f"| {h} px | {n['models']['keypoint']['test_by_height'][h]['n']} | "
            + " | ".join(_f(v[m]) for m in MODELS)
            + f" | {v['mvitv2_s'] - v['keypoint']:+.3f} |"
        )
    out += [
        "",
        "## Test by site (macro-F1 / accuracy, mean over seeds)",
        "",
        "Macro-F1 averages over every class a model predicts, so a site with few classes "
        "present is low"
        " whenever a model predicts absent classes: read accuracy there.",
        "",
        "| Site | n | classes present | " + " | ".join(NAMES[m] for m in MODELS) + " |",
        "|---|---|---|---|---|---|",
    ]
    for k in n["models"]["keypoint"]["test_by_site"]:
        r0 = n["models"]["keypoint"]["test_by_site"][k]
        out.append(
            f"| {k} | {r0['n']} | {r0['classes_present']} | "
            + " | ".join(
                f"{_f(n['models'][m]['test_by_site'][k]['mean'])} / "
                f"{_f(n['models'][m]['test_by_site'][k]['accuracy'])}"
                for m in MODELS
            )
            + " |"
        )
    out += [
        "",
        "## Sensitivity (test macro-F1, mean over seeds)",
        "",
        "| Subset | n windows | clips | " + " | ".join(NAMES[m] for m in MODELS) + " |",
        "|---|---|---|---|---|---|",
    ]
    for k in n["models"]["keypoint"]["test_sensitivity"]:
        r = n["models"]["keypoint"]["test_sensitivity"][k]
        out.append(
            f"| {k} | {r['n']} | {r['n_clips']} | "
            + " | ".join(_f(n["models"][m]["test_sensitivity"][k]["mean"]) for m in MODELS)
            + " |"
        )
    q = n["qwen_subset_test"]
    out += [
        "",
        f"## Four models on P2's balanced Qwen sample, test ({q['n']} windows, 50 per class)",
        "",
        "| Model | Macro-F1 | Accuracy | 95 % CI (s0) |",
        "|---|---|---|---|",
    ]
    for m in (*MODELS, "qwen3_vl"):
        r = q[m]
        sdv = f" ± {_f(r['test_macro_f1']['sd'])}" if r["test_macro_f1"]["sd"] > 1e-9 else ""
        out.append(
            f"| {NAMES[m]} | {_f(r['test_macro_f1']['mean'])}{sdv} | "
            f"{_f(r['test_accuracy']['mean'])} | "
            f"{r['ci_s0'][0]:.3f}–{r['ci_s0'][1]:.3f} |"
        )
    out += [
        "",
        "Paired (s0): "
        + "; ".join(
            f"Qwen − {PAIR_NAMES.get(k[len('qwen3_vl_minus_') :], k)} {v['diff']:+.3f} "
            f"({v['ci'][0]:.3f} to {v['ci'][1]:.3f})"
            for k, v in q["paired"].items()
        ),
        "",
    ]
    return "\n".join(out)


def figures(n: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    seeds = n["run"]["seeds"]
    paths = []
    # 1. val vs test per model: seed points, test CIs
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, m in enumerate(MODELS):
        r = n["models"][m]
        y = len(MODELS) - 1 - i
        ax.scatter(
            r["val_macro_f1"]["mean"],
            y + 0.15,
            marker="D",
            s=40,
            facecolor="white",
            edgecolor=COLOURS[m],
            lw=1.6,
            zorder=3,
        )
        for j, s in enumerate(seeds):
            lo, hi = r["test_ci_per_seed"][s]
            yy = y - 0.12 + 0.1 * j - 0.1
            ax.plot([lo, hi], [yy, yy], color=COLOURS[m], lw=1.4, alpha=0.6)
            ax.scatter(r["test_macro_f1_per_seed"][s], yy, s=26, color=COLOURS[m], zorder=3)
        ax.text(
            1.0,
            y,
            f"val {r['val_macro_f1']['mean']:.3f} → test {r['test_macro_f1']['mean']:.3f}",
            va="center",
            ha="right",
            fontsize=9,
            color="#333",
        )
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in reversed(MODELS)])
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("macro-F1 (◇ val mean; ● test per seed with 95 % clip-bootstrap interval)")
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_title(
        f"Validation vs held-out test (n = {n['run']['n_test']} test windows)", fontsize=11
    )
    p = out / "p1_test_vs_val_models.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    # 2. paired differences val vs test
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, d in enumerate(DIFFS):
        y = len(DIFFS) - 1 - i
        for split in ("val", "test"):
            for j, s in enumerate(seeds):
                x = n["paired"][d][split]["per_seed"][s]
                yy = y + (0.18 if split == "val" else -0.12) + 0.07 * (j - 1)
                c = "#8a8a8a" if split == "val" else "#1f1f1f"
                ax.plot(x["ci"], [yy, yy], color=c, lw=1.3)
                ax.scatter(x["diff"], yy, s=20, color=c, zorder=3)
    ax.axvline(0, color="#b5533c", lw=1, ls="--")
    ax.set_yticks(range(len(DIFFS)), [DIFF_NAMES[d] for d in reversed(DIFFS)])
    ax.set_xlabel(
        "paired macro-F1 difference, 95 % clip bootstrap\n"
        "(grey: val, black: test; one line per seed)"
    )
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_title("Paired differences: validation vs held-out test", fontsize=11)
    p = out / "p1_test_paired_differences.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    # 3. test by person height
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(HEIGHTS))
    for m in MODELS:
        r = n["models"][m]["test_by_height"]
        ax.plot(
            x, [r[h]["mean"] for h in HEIGHTS], marker="o", lw=2, color=COLOURS[m], label=NAMES[m]
        )
    ax.set_xticks(
        x, [f"{h} px\n(n={n['models']['keypoint']['test_by_height'][h]['n']})" for h in HEIGHTS]
    )
    ax.set_ylabel("test macro-F1")
    ax.set_ylim(0.2, 1.0)
    ax.grid(axis="y", color="#e5e5e5")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Held-out test by person height (bins fixed on train)", fontsize=11)
    p = out / "p1_test_by_height.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--val-compare", type=Path, required=True)
    ap.add_argument("--val-numbers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path)
    a = ap.parse_args(argv)
    rd = lambda p: json.loads(p.read_text())  # noqa: E731
    dev = a.run / "PROTOCOL_DEVIATION.json"
    n = consolidate(
        rd(a.run / "final.json"),
        rd(a.run / "test_compare.json"),
        rd(a.run / "qwen_subset_compare_test.json"),
        rd(a.val_compare),
        rd(a.val_numbers),
        rd(dev) if dev.exists() else None,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "p1_test_numbers.json").write_text(json.dumps(n, indent=1))
    (a.out / "p1_test_tables.md").write_text(tables(n), encoding="utf-8")
    if a.figures:
        a.figures.mkdir(parents=True, exist_ok=True)
        for p in figures(n, a.figures):
            print(p)
    print(a.out / "p1_test_tables.md")


if __name__ == "__main__":
    main()
