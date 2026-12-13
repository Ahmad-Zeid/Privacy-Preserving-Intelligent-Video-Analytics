"""P1 final numbers and figures, recomputed from saved predictions and result files only.

    python -m evaluation.team2.p1_final_figures --study STUDY --p2 P2_DIR --val-compare VC.json \\
        --golden GOLDEN_EVAL_DIR --audit AUDIT.json --throughput TP.json --out OUT

STUDY holds W32-s{0,1,2}/val_probs.npz; P2_DIR P2's val_probs.npz (MViTv2-S); VC.json the output
of behavior/actions/val_compare.py; GOLDEN_EVAL_DIR the output of evaluation/team2/golden_eval.py
(golden_eval.json, gt_object_coverage.json, fp_vs_meva.json). Writes p1_final_numbers.json (every
number the figures show) and the figures below. Validation results are titled "val", golden
results "golden (held out)"; nothing here reads test data.

Colours (checked with the dataviz palette validator: lightness, chroma, colour-blind separation,
contrast): keypoint #0072B2, RGB #D55E00, fusion #009E73; every series is also labelled directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from behavior.actions.fusion import fuse, load_aligned

C_KP, C_RGB, C_FUS, C_INK, C_GRID = "#0072B2", "#D55E00", "#009E73", "#333333", "#DDDDDD"
SEEDS = ("W32-s0", "W32-s1", "W32-s2")


def _style(plt) -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": "#888888",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": C_GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })  # fmt: skip


def per_class(y: np.ndarray, pred: np.ndarray, k: int) -> dict:
    """Precision, recall, F1 per class and the confusion matrix (rows true, cols predicted; an
    abstention, pred -1, counts as wrong and is its own last column)."""
    cm = np.zeros((k, k + 1), int)
    for t, p in zip(y, pred, strict=True):
        cm[t, p if p >= 0 else k] += 1
    tp = np.diag(cm[:, :k]).astype(float)
    prec = np.divide(tp, cm[:, :k].sum(0), out=np.zeros(k), where=cm[:, :k].sum(0) > 0)
    rec = tp / cm.sum(1)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=prec + rec > 0)
    return {"precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "support": cm.sum(1).tolist(), "confusion": cm.tolist()}  # fmt: skip


def action_numbers(study: Path, p2: Path, vc: dict) -> dict:
    out: dict = {"seeds": {}}
    for s in SEEDS:
        pa, pb, y, classes, (ea, eb), _ = load_aligned(study / s, p2, "val")
        k = len(classes)
        w = vc["seeds"][s]["mvitv2_s"]["fusion"]["weight_keypoint"]
        preds = {
            "keypoint": np.where(ea, -1, pa.argmax(1)),
            "rgb": np.where(eb, -1, pb.argmax(1)),
            "fusion": np.where(ea & eb, -1, fuse(pa, pb, w).argmax(1)),
        }
        out["classes"] = classes
        out["n"] = int(len(y))
        out["seeds"][s] = {m: per_class(y, p, k) for m, p in preds.items()}
        out["seeds"][s]["fusion_weight"] = w
        out["seeds"][s]["weight_curve"] = vc["seeds"][s]["mvitv2_s"]["fusion"]["weight_curve"]
    for m in ("keypoint", "rgb", "fusion"):
        f1 = np.array([out["seeds"][s][m]["f1"] for s in SEEDS])
        out[f"{m}_per_class_f1_mean"] = f1.mean(0).round(4).tolist()
        out[f"{m}_per_class_f1_sd"] = f1.std(0, ddof=1).round(4).tolist()
        out[f"{m}_macro_f1_per_seed"] = f1.mean(1).round(4).tolist()
    return out


def fig_confusion(nums: dict, out: Path, plt) -> Path:
    classes, k = nums["classes"], len(nums["classes"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (m, title) in zip(
        axes,
        (
            ("keypoint", "Keypoint W32 (mean of 3 seeds)"),
            ("rgb", "RGB MViTv2-S (1 run)"),
            ("fusion", "Fusion w=0.5 (mean of 3 seeds)"),
        ),
        strict=True,
    ):
        cm = np.mean([np.array(nums["seeds"][s][m]["confusion"], float) for s in SEEDS], 0)
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm[:, :k], cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                v = norm[i, j]
                ax.text(j, i, f"{v:.2f}" if v >= 0.01 else "", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.55 else C_INK)  # fmt: skip
        ax.set_xticks(range(k), classes, rotation=45, ha="right")
        ax.set_yticks(range(k), classes if ax is axes[0] else [""] * k)
        ax.set_xlabel("predicted")
        ax.grid(False)
        ax.set_title(title)
    axes[0].set_ylabel("true")
    fig.suptitle(f"Val confusion matrices, row-normalised (n = {nums['n']:,} windows)", y=1.02)
    p = out / "p1_val_confusion_matrices.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_weight_curve(nums: dict, vc: dict, out: Path, plt) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s, ls in zip(SEEDS, ("-", "--", ":"), strict=True):
        wc = nums["seeds"][s]["weight_curve"]
        w = sorted(float(x) for x in wc)
        ax.plot(w, [wc[str(x)] for x in w], ls, color=C_FUS, lw=1.6, label=s)
    rgb = vc["seeds"]["W32-s0"]["mvitv2_s"]["mvitv2_s"]["macro_f1"]
    ax.axhline(rgb, color=C_RGB, lw=1, label=f"RGB alone {rgb:.3f}")
    ax.axvline(0.5, color=C_INK, lw=0.8, ls="--")
    ax.text(0.51, ax.get_ylim()[0] + 0.01, "frozen w = 0.5", fontsize=8, color=C_INK)
    ax.set_xlabel("keypoint weight w (0 = RGB only, 1 = keypoint only)")
    ax.set_ylabel("val macro-F1")
    ax.set_title("Fusion-weight sensitivity (val; weight chosen on val, frozen before test)")
    ax.legend(frameon=False, fontsize=8)
    p = out / "p1_fusion_weight_sensitivity.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def golden_numbers(golden: Path, audit: dict) -> dict:
    g = json.loads((golden / "golden_eval.json").read_text())
    cov = json.loads((golden / "gt_object_coverage.json").read_text())
    fp = json.loads((golden / "fp_vs_meva.json").read_text())
    res = {}
    for key, r in g["results"].items():
        res[key] = {
            "per_type": {
                t: {x: r["per_type"][t].get(x) for x in ("n_true", "n_pred", "tp", "fp", "fn")}
                for t in g["scored_types"]
            },  # fmt: skip
            "micro": r["micro"],
            "macro_f1_supported_types": r["macro_f1_supported_types"],
            "fp_on_meva_other_objects": sum("other" in x["object_type"] for x in fp[key]),
            "fp_within_2s_of_meva_object_activity": sum(bool(x["meva_within_2s"]) for x in fp[key]),
            "n_fp": len(fp[key]),
        }
    return {
        "commit": g["commit"],
        "truth": g["truth"],
        "scored_types": g["scored_types"],
        "unscorable_types": g["unscorable_types"],
        "d5_meva_boxes": res,
        "d6_team1_tracks": None,  # no Team 1 tracks for the golden clips yet
        "label_object_coverage": [
            {"clip": c, "type": t, "t_start": a, "t_end": b, "objects_boxed": n, "max_share": s}
            for c, t, a, b, n, s in cov
        ],
        "audit": {k: audit[k] for k in ("n_events", "events_per_type", "errors", "for_review")},
    }


def fig_golden(gn: dict, out: Path, plt) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    cov = gn["label_object_coverage"]
    short = {"unattended_object": "unattended", "abandoned_object": "abandoned",
             "handoff": "handoff", "taken_by_non_owner": "taken by non-owner"}  # fmt: skip
    names = [f"{c['clip']} {short.get(c['type'], c['type'])} {c['t_start']:.0f} s" for c in cov]
    vals = [min(1.0, c["max_share"]) for c in cov]
    a1.barh(range(len(cov)), vals, color=C_KP, height=0.6)
    for i, v in enumerate(vals):
        a1.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=8, color=C_INK)
    a1.set_yticks(range(len(cov)), names, fontsize=8)
    a1.invert_yaxis()
    a1.set_xlim(0, 1.15)
    a1.set_xlabel("share of the labelled interval in which MEVA boxes the object")
    a1.set_title("Why D5 on MEVA boxes cannot see most golden events")
    types = gn["scored_types"]
    x = np.arange(len(types))
    for off, (key, col, lab) in zip(
        (-0.2, 0.2),
        (("gt/transformer", C_FUS, "transformer"), ("gt/rules", C_KP, "rules")),
        strict=True,
    ):
        r = gn["d5_meva_boxes"][key]["per_type"]
        a2.bar(
            x + off, [r[t]["fp"] for t in types], 0.38, color=col, label=f"{lab}: false positives"
        )
        for i, t in enumerate(types):
            a2.text(i + off, r[t]["fp"] + 0.2, f"TP {r[t]['tp']}", ha="center", fontsize=7)
    a2.plot(x, [gn["d5_meva_boxes"]["gt/rules"]["per_type"][t]["n_true"] for t in types], "D",
            color=C_INK, ms=6, ls="none", label="golden events (support)")  # fmt: skip
    a2.set_xticks(x, [t.replace("_", "\n") for t in types], fontsize=8)
    a2.set_ylabel("events")
    a2.set_title("D5 (MEVA boxes): 0 of 11 golden events found")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle("Golden event clips (held out, 8 clips, 11 labelled events)", y=1.02)
    p = out / "p1_golden_d5.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_throughput(tp: dict, out: Path, plt) -> Path:
    runs = tp["runs"]
    names = list(runs)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    v = [runs[n]["x_realtime"] for n in names]
    ax.barh(range(len(names)), v, color=C_KP, height=0.55)
    for i, n in enumerate(names):
        ax.text(v[i] * 1.1, i, f"{v[i]:.0f}x real time, {runs[n]['ms_per_frame']} ms/frame",
                va="center", fontsize=8)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(1, 2000)
    ax.axvline(1, color=C_INK, lw=0.8)
    ax.set_xlabel("speed relative to real time (log scale; > 1 = faster than the video)")
    ax.set_title(
        f"Team 2 stage only, {tp['video_s']:.0f} s clip, laptop CPU, {tp['threads']} torch threads"
    )
    p = out / "p1_throughput.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_architecture(out: Path, plt) -> Path:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    boxes = [  # x, y, width, text, fill
        (0.1, 1.6, 1.1, "video", "#F2F2F2"),
        (1.6, 1.6, 2.8, "Team 1 perception\ndetector + tracker + re-ID\n"
         "RTMPose keypoints, heads blurred", "#F2F2F2"),
        (4.8, 1.6, 1.4, "tracks.jsonl\n(contract)", "#FFFFFF"),
        (6.7, 2.75, 2.7, "P1 keypoint action model\nST-GCN W32 (frozen)", "#DCEAF6"),
        (6.7, 1.6, 2.7, "P2 RGB actions (MViTv2-S)\nlate fusion w = 0.5", "#FBE3D6"),
        (6.7, 0.45, 2.7, "P3 ownership\npair transformer (0.3, 0.5 s)", "#DDF2EA"),
        (9.9, 1.6, 2.1, "event engine\n7 indicators\nconfigs/indicators.yaml", "#F2F2F2"),
        (12.4, 1.6, 1.5, "ownership.jsonl\nevents.jsonl", "#FFFFFF"),
    ]  # fmt: skip
    centers = []
    for x, y, w, text, col in boxes:
        ax.add_patch(
            FancyBboxPatch((x, y), w, 1.0, boxstyle="round,pad=0.05", fc=col, ec="#666666")
        )
        ax.text(x + w / 2, y + 0.5, text, ha="center", va="center", fontsize=8)
        centers.append((x, y, w))

    def arrow(i, j):
        (x1, y1, w1), (x2, y2, _) = centers[i], centers[j]
        ax.add_patch(
            FancyArrowPatch(
                (x1 + w1 + 0.05, y1 + 0.5),
                (x2 - 0.05, y2 + 0.5),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#555555",
            )
        )

    for i, j in ((0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (3, 6), (4, 6), (5, 6), (6, 7)):
        arrow(i, j)
    ax.text(6.5, 4.0, "Team 2 (behaviour), reads only the tracks contract", fontsize=9, color=C_INK)
    ax.text(
        0.2,
        0.1,
        "RGB scores need P2's per-person scorer on tracks (not delivered); "
        "zone indicators need configs/zones/<camera>.yaml",
        fontsize=8,
        color="#666666",
    )
    p = out / "p1_system_architecture.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for a in ("--study", "--p2", "--val-compare", "--golden", "--audit", "--throughput", "--out"):
        p.add_argument(a, type=Path, required=True)
    a = p.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    a.out.mkdir(parents=True, exist_ok=True)
    vc = json.loads(a.val_compare.read_text())
    nums = action_numbers(a.study, a.p2, vc)
    gn = golden_numbers(a.golden, json.loads(a.audit.read_text()))
    tp = json.loads(a.throughput.read_text())
    figs = [
        fig_confusion(nums, a.out, plt),
        fig_weight_curve(nums, vc, a.out, plt),
        fig_golden(gn, a.out, plt),
        fig_throughput(tp, a.out, plt),
        fig_architecture(a.out, plt),
    ]
    (a.out / "p1_final_numbers.json").write_text(
        json.dumps({"val_actions": nums, "golden_events": gn, "throughput": tp}, indent=1)
    )
    print("\n".join(str(f) for f in figs))


if __name__ == "__main__":
    main()
