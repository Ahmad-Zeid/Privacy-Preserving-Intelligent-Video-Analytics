"""Val-only comparison of the frozen keypoint model with P2's models, and the fusion weight freeze.

    python -m behavior.actions.val_compare --manifest MANIFEST --p2 mvitv2_s=DIR [--p2 qwen3_vl=DIR]
        --study runs/study-v2/rtmpose-m-v2 --out OUT_DIR [--figures]

Reads only val_probs.npz files (never test). For every selected W32 seed and every P2 model, on
the windows both scored (matched by sample_id; the true label of every matched window must agree):
macro-F1, accuracy, per class, per person-height bin (our train-fixed bins), per site, and a
clip-level bootstrap interval. Fusion with `fuse_with` (configs/actions/p1_final.yaml): the
keypoint weight chosen on all of val (behavior.actions.fusion.choose_weight; this is the weight
decision 0010 rule 1 freezes) and, because that in-sample number is optimistic, an out-of-fold
estimate: the weight chosen on 4/5 of the val clips and applied to the held-out fifth. Paired
differences (P2 model - keypoint, fused - keypoint) get a paired clip bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from behavior.actions.final_eval import clip_bootstrap, clip_of, frozen_weights_yaml, report
from behavior.actions.fusion import WEIGHT_GRID, choose_weight, fuse, load_aligned
from behavior.actions.metrics import macro_f1

ROOT = Path(__file__).resolve().parents[2]
FINAL_CFG = ROOT / "configs" / "actions" / "p1_final.yaml"


def val_clips(manifest: Path) -> dict[str, str]:
    """sample_id -> clip_id for the val windows of the manifest."""
    out = {}
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "val":
                out[r["sample_id"]] = clip_of(r["video"])
    return out


def _pred(p: np.ndarray, empty: np.ndarray) -> np.ndarray:
    pred = p.argmax(1)
    pred[empty] = -1  # empty skeleton: abstain, counted wrong (D-E)
    return pred


def paired_diff(y, pred_a, pred_b, clips, k, n=2000, seed=0, level=0.95) -> dict:
    """macro-F1(b) - macro-F1(a) on the same windows, with a paired clip bootstrap interval."""
    clips = np.asarray(clips)
    ids = np.unique(clips)
    rows = {c: np.flatnonzero(clips == c) for c in ids}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = np.concatenate([rows[c] for c in rng.choice(ids, len(ids), replace=True)])
        stats.append(macro_f1(y[idx], pred_b[idx], k) - macro_f1(y[idx], pred_a[idx], k))
    a = (1 - level) / 2
    d = macro_f1(y, pred_b, k) - macro_f1(y, pred_a, k)
    return {"diff": d, "ci": [float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))]}


def oof_fusion(pa, pb, y, clips, k, folds=5, seed=0) -> dict:
    """Weight chosen on the other folds' clips, applied to each held-out fold of clips."""
    ids = np.unique(clips)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(ids), np.arange(len(ids)) % folds, strict=True))
    f = np.array([fold_of[c] for c in clips])
    pred, weights = np.empty(len(y), int), []
    for i in range(folds):
        tr, te = f != i, f == i
        w = choose_weight(pa[tr], pb[tr], y[tr], WEIGHT_GRID)
        weights.append(w)
        pred[te] = fuse(pa[te], pb[te], w).argmax(1)
    return {"macro_f1": macro_f1(y, pred, k), "fold_weights": weights, "folds": folds, "pred": pred}


def compare(cfg: dict, study: Path, p2: dict[str, Path], manifest: Path) -> dict:
    clip_map = val_clips(manifest)
    boot = cfg["bootstrap"]
    out: dict = {"seeds": {}, "fuse_with": cfg["fuse_with"], "bootstrap": boot}
    for run in cfg["selected"]["runs"]:
        z = np.load(study / run / "val_probs.npz")
        hb = dict(zip(z["sample_ids"].tolist(), z["height_bins"].tolist(), strict=True))
        seed: dict = {}
        for name, d in p2.items():
            pa, pb, y, classes, (ea, eb), dropped = load_aligned(study / run, d, "val")
            # sample ids of the matched windows, in a's order (load_aligned keeps a's order)
            ib = set(np.load(d / "val_probs.npz")["sample_id"].astype(str).tolist())
            ids = [s for s in z["sample_ids"].tolist() if s in ib]
            clips = np.array([clip_map[s] for s in ids])
            heights = [hb[s] for s in ids]
            k = len(classes)
            pk, pr = _pred(pa, ea), _pred(pb, eb)
            row = {
                "n_matched": int(len(y)),
                "dropped": dropped,
                "keypoint": report(y, pk, classes, heights, clips, set(), boot),
                name: report(y, pr, classes, heights, clips, set(), boot),
                f"{name}_minus_keypoint": paired_diff(y, pk, pr, clips, k, **boot),
            }
            if name == cfg["fuse_with"]:
                w = choose_weight(pa, pb, y)
                pf = _pred(fuse(pa, pb, w), ea & eb)
                oof = oof_fusion(pa, pb, y, clips, k)
                oof["macro_f1_ci_clip_bootstrap"] = clip_bootstrap(y, oof["pred"], clips, k, **boot)
                row["fusion"] = {
                    "weight_keypoint": w,
                    "in_sample": report(y, pf, classes, heights, clips, set(), boot),
                    "out_of_fold": {kk: v for kk, v in oof.items() if kk != "pred"},
                    "fused_minus_rgb_out_of_fold": paired_diff(
                        y, pr, oof["pred"], clips, k, **boot
                    ),
                    "fused_minus_keypoint_out_of_fold": paired_diff(
                        y, pk, oof["pred"], clips, k, **boot
                    ),  # fmt: skip
                    "weight_curve": {
                        str(float(g)): macro_f1(y, fuse(pa, pb, g).argmax(1), k)
                        for g in WEIGHT_GRID
                    },
                }
            seed[name] = row
        out["seeds"][run] = seed
    fw = cfg["fuse_with"]
    if fw in p2:
        out["frozen_fusion_weights_block"] = frozen_weights_yaml(
            {fw: {r: out["seeds"][r][fw]["fusion"] for r in out["seeds"]}}, fw
        )
    return out


def figures(res: dict, out_dir: Path) -> list[Path]:
    """Three PNGs (val): macro-F1 per model with clip-bootstrap CIs, per class, per height."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from behavior.actions.study_report import BLUE, GRID, INK, MUTED, ORANGE, _style

    green = "#3fa244"
    out_dir.mkdir(parents=True, exist_ok=True)
    fw, runs = res["fuse_with"], list(res["seeds"])
    rows = [res["seeds"][r][fw] for r in runs]
    paths = []

    def save(fig, name):
        fig.savefig(out_dir / name, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(out_dir / name)

    models = (
        ("keypoint (ST-GCN W32)", BLUE, lambda r: r["keypoint"]),
        ("RGB (MViTv2-S, blurred)", ORANGE, lambda r: r[fw]),
        ("late fusion (out-of-fold)", green, lambda r: r["fusion"]["out_of_fold"]),
    )
    # 1. macro-F1 per seed, CI of the keypoint and RGB models
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for j, (_, col, get) in enumerate(models):
        for i, r in enumerate(rows):
            m = get(r)
            y = m["macro_f1"]
            ci = m.get("macro_f1_ci_clip_bootstrap")
            x = j + (i - 1) * 0.18
            if ci:
                ax.plot([x, x], ci, color=col, lw=2, alpha=0.5, solid_capstyle="round")
            ax.scatter([x], [y], s=40, color=col, edgecolor="white", linewidth=1, zorder=3)
        ax.text(j, max(get(r)["macro_f1"] for r in rows) + 0.045,
                f"{np.mean([get(r)['macro_f1'] for r in rows]):.3f}", ha="center", color=INK,
                fontsize=9)  # fmt: skip
    ax.set_xticks(range(len(models)), [m[0] for m in models], fontsize=9)
    ax.set_ylabel("val macro-F1 (8 classes)", color=INK, fontsize=9)
    ax.set_ylim(0.6, 0.95)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("Seeds 0-2 of the keypoint model; bars = 95% clip-bootstrap interval",
                 fontsize=9, color=MUTED, loc="left")  # fmt: skip
    _style(ax)
    save(fig, "val_models_macro_f1.png")

    # 2. per-class accuracy (recall), mean over seeds
    classes = list(rows[0]["keypoint"]["per_class_accuracy"])
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    wbar = 0.26
    for j, (lab, col, get) in enumerate(models[:2] + (("late fusion (in-sample weight)", green,
                                         lambda r: r["fusion"]["in_sample"]),)):  # fmt: skip
        vals = [np.mean([get(r)["per_class_accuracy"][c] for r in rows]) for c in classes]
        ax.bar(np.arange(len(classes)) + (j - 1) * wbar, vals, wbar - 0.03, color=col, label=lab)
    ax.set_xticks(range(len(classes)), [c.replace("_", " ") for c in classes], fontsize=9)
    ax.set_ylabel("val recall (mean of 3 seeds)", color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _style(ax)
    save(fig, "val_models_per_class.png")

    # 3. by person height
    bins = ["<50", "50-100", "100-200", ">=200"]
    have = [b for b in bins if b in rows[0]["keypoint"]["by_person_height"]] or sorted(
        rows[0]["keypoint"]["by_person_height"]
    )
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for lab, col, get in models[:2]:
        vals = [np.mean([get(r)["by_person_height"][b]["macro_f1"] or np.nan for r in rows])
                for b in have]  # fmt: skip
        ax.plot(range(len(have)), vals, color=col, lw=2, marker="o", ms=7, label=lab)
    n = [rows[0]["keypoint"]["by_person_height"][b]["n"] for b in have]
    ax.set_xticks(range(len(have)), [f"{b} px\n(n={k})" for b, k in zip(have, n, strict=True)],
                  fontsize=8)  # fmt: skip
    ax.set_ylabel("val macro-F1", color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    save(fig, "val_models_by_height.png")
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True, help="folder holding W32-s{0,1,2}/")
    p.add_argument("--p2", action="append", required=True, help="NAME=dir with val_probs.npz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(FINAL_CFG.read_text())
    p2 = {k: Path(v) for k, v in (s.split("=", 1) for s in a.p2)}
    res = compare(cfg, a.study, p2, a.manifest)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "val_compare.json").write_text(json.dumps(res, indent=1))
    if a.figures:
        figures(res, a.out / "figures")
    print(res.get("frozen_fusion_weights_block", ""))
    print(f"-> {a.out / 'val_compare.json'}")


if __name__ == "__main__":
    main()
