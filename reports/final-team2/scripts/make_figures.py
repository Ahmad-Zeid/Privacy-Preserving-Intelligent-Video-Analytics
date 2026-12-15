"""Draw the report's two data figures (vector PDF) from saved result JSON only.

Usage:
    python make_figures.py NUMBERS OUT_ACTIONS COMPARE OUT_CONFUSION

NUMBERS:  outputs/p1-test-report/p1_test_numbers.json (evaluation/team2/p1_test_report.py)
COMPARE:  results/p1-independent/20261214-075550/test_compare.json (the single test run)
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODELS = ("keypoint", "mvitv2_s", "fused")
NAMES = {"keypoint": "Keypoint ST-GCN", "mvitv2_s": "Blurred RGB MViTv2-S", "fused": "Late fusion"}
COLOURS = {"keypoint": "#0072B2", "mvitv2_s": "#D55E00", "fused": "#009E73"}
CLASSES = ["pick_up", "put_down", "carry", "transfer", "enter", "exit", "sit_down", "stand_up"]
BINS = ["<50", "50-100", "100-200", ">=200"]
BIN_LABELS = ["<50", "50–100", "100–200", "≥200"]
# Validation macro-F1 by person height (keypoint and fusion: mean of 3 seeds; RGB: one run), from
# docs/results/p1-final-results.md section 4 ("Person size").
VAL_BY_HEIGHT = {
    "keypoint": [0.239, 0.640, 0.766, 0.782],
    "mvitv2_s": [0.603, 0.782, 0.853, 0.861],
    "fused": [0.608, 0.812, 0.871, 0.874],
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
        }
    )


def _panel_val_test(ax, models: dict) -> None:
    for i, m in enumerate(MODELS):
        val = models[m]["val_macro_f1"]
        val = val["mean"] if isinstance(val, dict) else val
        ax.plot(i - 0.18, val, marker="D", mfc="white", mec=COLOURS[m], ms=4.5, ls="none")
        seeds = models[m]["test_macro_f1_per_seed"]
        cis = models[m]["test_ci_per_seed"]
        keys = list(seeds)[:1] if m == "mvitv2_s" else list(seeds)  # RGB: one run
        for j, k in enumerate(keys):
            lo, hi = cis[k]
            err = [[seeds[k] - lo], [hi - seeds[k]]]
            x = i + 0.08 + 0.09 * j
            ax.errorbar(x, seeds[k], yerr=err, fmt="o", color=COLOURS[m], ms=3, lw=0.9, capsize=1.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Keypoint", "RGB", "Fusion"])
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.64, 0.90)
    ax.set_xlim(-0.5, 2.6)
    ax.set_title("(a) Val (◇) vs. test per seed", fontsize=7.5)
    ax.grid(axis="y", lw=0.3, color="#ddd")


def _panel_height(ax, models: dict) -> None:
    for m in MODELS:
        test = [models[m]["test_by_height"][b]["mean"] for b in BINS]
        ax.plot(range(4), test, marker="o", ms=3, color=COLOURS[m], lw=1.2, label=NAMES[m])
        ax.plot(range(4), VAL_BY_HEIGHT[m], ls="--", lw=0.8, color=COLOURS[m], alpha=0.6)
    counts = [models["keypoint"]["test_by_height"][b]["n"] for b in BINS]
    ax.set_xticks(range(4))
    ticks = [f"{b}\nn={n}" for b, n in zip(BIN_LABELS, counts, strict=True)]
    ax.set_xticklabels(ticks, fontsize=6.3)
    ax.set_xlabel("Person height (px); n = test windows")
    ax.set_ylim(0.2, 0.92)
    ax.set_title("(b) By person height (test —, val - -)", fontsize=7.5)
    ax.grid(axis="y", lw=0.3, color="#ddd")


def _panel_paired(ax, paired: dict) -> None:
    rows = [
        ("mvitv2_s_minus_keypoint", "RGB − keypoint", COLOURS["mvitv2_s"]),
        ("fused_minus_mvitv2_s", "Fusion − RGB", COLOURS["fused"]),
        ("fused_minus_keypoint", "Fusion − keypoint", "#555555"),
    ]
    y, ticks, labels = 0.0, [], []
    for key, label, colour in rows:
        for split, marker in (("val", "D"), ("test", "o")):
            for j, r in enumerate(paired[key][split]["per_seed"].values()):
                err = [[r["diff"] - r["ci"][0]], [r["ci"][1] - r["diff"]]]
                face = "white" if split == "val" else colour
                ax.errorbar(
                    r["diff"],
                    y + 0.22 * j,
                    xerr=err,
                    fmt=marker,
                    color=colour,
                    ms=2.8,
                    lw=0.8,
                    capsize=1.2,
                    mfc=face,
                )
            ticks.append(y + 0.22)
            labels.append(f"{label}\n({split})")
            y += 1
        y += 0.3
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference in macro-F1 (95% clip-bootstrap CI)")
    ax.set_title("(c) Paired differences, seeds 0–2", fontsize=7.5)
    ax.grid(axis="x", lw=0.3, color="#ddd")


def figure_actions(numbers_path: str, out: str) -> None:
    with open(numbers_path, encoding="utf-8") as f:
        d = json.load(f)
    widths = {"width_ratios": [1.0, 1.15, 1.25]}
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw=widths)
    _panel_val_test(ax[0], d["models"])
    _panel_height(ax[1], d["models"])
    _panel_paired(ax[2], d["paired"])
    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.07),
    )
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out, bbox_inches="tight", dpi=220)
    plt.close(fig)


def figure_confusion(compare_path: str, out: str) -> None:
    with open(compare_path, encoding="utf-8") as f:
        shared = json.load(f)["seeds"]["W32-s0"]["shared"]
    titles = {
        "keypoint": "Keypoint ST-GCN (seed 0)",
        "mvitv2_s": "Blurred RGB MViTv2-S",
        "fused": "Late fusion (seed 0)",
    }
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55))
    for ax, m in zip(axs, MODELS, strict=True):
        full = np.asarray(shared[m]["per_class"]["confusion"], float)
        assert full[:, 8:].sum() == 0, "abstentions present"
        cm = full[:, :8]
        rows = cm / cm.sum(1, keepdims=True)
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                if rows[i, j] >= 0.005:
                    colour = "white" if rows[i, j] > 0.55 else "#222"
                    text = f"{100 * rows[i, j]:.0f}"
                    ax.text(j, i, text, ha="center", va="center", fontsize=5.2, color=colour)
        ax.set_xticks(range(8))
        ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(8))
        ax.set_yticklabels(CLASSES if m == "keypoint" else [], fontsize=6)
        ax.set_title(titles[m], fontsize=7.5)
        ax.set_xlabel("predicted", fontsize=6.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axs[0].set_ylabel("true", fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main(argv: list[str]) -> None:
    numbers, out_actions, compare, out_confusion = argv
    _style()
    figure_actions(numbers, out_actions)
    figure_confusion(compare, out_confusion)
    print("wrote", out_actions, out_confusion)


if __name__ == "__main__":
    main(sys.argv[1:])
