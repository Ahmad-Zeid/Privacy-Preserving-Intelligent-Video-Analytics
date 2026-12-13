"""P2's data-size ablation (MViTv2-S, 35 % vs 100 % of train), checked and recomputed from files.

    python -m evaluation.team2.p2_data_size --root DATA_ROOT --out OUT [--figure]

Config: configs/actions/p2_data_size.yaml. Nothing is trained. For each run folder it checks that
the run is on split v2 (every val window of the pinned manifest v2, labels equal), in P1's class
order, with valid probabilities; that the 35 % run and the reported 100 % 4-epoch run share every
setting in `must_match` and the epoch count; and that n_train is 35 % of the full train set. Then
it recomputes macro-F1, accuracy, per-class precision/recall/F1 and a clip-level bootstrap interval
from val_probs.npz.

The controlled comparison is 35 % vs 100 % at 4 epochs. P2 did not share the 100 %, 4-epoch
predictions, so that arm is P2's reported number: the difference has no paired interval. The 100 %,
8-epoch final model is shown for reference only (longer schedule), never as the ablation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from behavior.actions.final_eval import clip_bootstrap, clip_of
from behavior.actions.metrics import macro_f1

C_100, C_35, C_REF, C_INK = "#0072B2", "#D55E00", "#888888", "#333333"


def load_cfg(path: str | Path = "configs/actions/p2_data_size.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def manifest_val(manifest: Path) -> dict[str, tuple[str, str]]:
    """sample_id -> (label, clip) for the val windows of the manifest."""
    out = {}
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["split"] == "val":
                out[r["sample_id"]] = (r["label"], clip_of(r["video"]))
    return out


def check_probs(z, val: dict, classes: list[str]) -> dict:
    ids = [str(s) for s in z["sample_id"]]
    probs = z["probs"].astype(float)
    got = [str(c) for c in z["classes"]]
    labels = [got[i] for i in z["label"]]
    return {
        "n": len(ids),
        "ids_unique": len(set(ids)) == len(ids),
        "ids_equal_manifest_val": set(ids) == set(val),
        "labels_equal_manifest": all(
            val.get(s, (None,))[0] == lab for s, lab in zip(ids, labels, strict=True)
        ),
        "class_order_p1": got == classes,
        "probs_finite": bool(np.isfinite(probs).all()),
        "rows_sum_to_1": bool(np.allclose(probs.sum(1), 1, atol=1e-3)),
    }


def per_class(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    k = len(classes)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=prec + rec > 0)
    return {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                "support": int(cm[i].sum())} for i, c in enumerate(classes)}  # fmt: skip


def run_numbers(run: Path, val: dict, classes: list[str], boot: dict) -> dict:
    meta = json.loads((run / "metrics.json").read_text())
    with open(run / "history.csv", newline="") as f:
        hist = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    z = np.load(run / "val_probs.npz", allow_pickle=False)
    checks = check_probs(z, val, classes)
    y, pred = z["label"].astype(int), z["probs"].argmax(1)
    clips = [val[str(s)][1] for s in z["sample_id"]]
    k = len(classes)
    f1 = macro_f1(y, pred, k)
    return {
        "files_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(run.glob("*"))
            if p.is_file()
        },  # fmt: skip
        "checks": checks,
        "config": meta["config"],
        "model": meta["model"],
        "n_train": meta["n_train"],
        "n_val": meta["n_val"],
        "best_epoch": meta["best_epoch"],
        "reported_val_macro_f1": meta["val_macro_f1"],
        "macro_f1": f1,
        "accuracy": float((y == pred).mean()),
        "matches_reported": abs(f1 - meta["val_macro_f1"]) < 5e-5,
        "macro_f1_ci_clip_bootstrap": clip_bootstrap(y, pred, clips, k, **boot),
        "n_clips": len(set(clips)),
        "per_class": per_class(y, pred, classes),
        "history": hist,
    }


def ablation(cfg: dict, root: Path, classes: list[str], manifest_sha: str) -> dict:
    man = root / cfg["manifest"]
    sha = hashlib.sha256(man.read_bytes()).hexdigest()
    if sha != manifest_sha:
        raise ValueError(f"{man} is not the pinned manifest v2 ({sha[:12]} != {manifest_sha[:12]})")
    val = manifest_val(man)
    runs = {name: run_numbers(root / rel, val, classes, cfg["bootstrap"])
            for name, rel in cfg["runs"].items()}  # fmt: skip
    r35, rep = runs["pct35_4ep"], cfg["reported_pct100_4ep"]
    full_n = runs["pct100_8ep"]["n_train"]
    c35 = r35["config"]
    protocol = {
        "same_settings": {
            k: [c35[k], rep[k] if k in rep else runs["pct100_8ep"]["config"][k]]
            for k in cfg["must_match"]
        },  # fmt: skip
        "same_epochs": c35["epochs"] == rep["epochs"],
        "train_fraction": c35["train_fraction"],
        "n_train_35": r35["n_train"],
        "n_train_100": full_n,
        "n_train_is_fraction": r35["n_train"] == int(full_n * c35["train_fraction"]),
        "same_val_windows": r35["checks"]["ids_equal_manifest_val"]
        and runs["pct100_8ep"]["checks"]["ids_equal_manifest_val"],
        "eval_split": "val (5,120 windows of split v2); test not used (eval_test false)",
    }
    protocol["ok"] = (
        all(a == b for a, b in protocol["same_settings"].values())
        and protocol["same_epochs"]
        and protocol["n_train_is_fraction"]
        and protocol["same_val_windows"]
        and all(all(r["checks"].values()) for r in runs.values())
        and not c35["eval_test"]
    )
    d_f1 = r35["macro_f1"] - rep["val_macro_f1"]
    effect = {
        "controlled": "35 % vs 100 % of train, both 4 epochs, blur team1, seed 0, same val windows",
        "macro_f1_35": r35["macro_f1"],
        "macro_f1_100_reported": rep["val_macro_f1"],
        "delta_macro_f1": d_f1,
        "retained_fraction": r35["macro_f1"] / rep["val_macro_f1"],
        "accuracy_35": r35["accuracy"],
        "accuracy_100_reported": rep["val_acc"],
        "delta_accuracy": r35["accuracy"] - rep["val_acc"],
        "delta_per_epoch": [
            round(h["val_macro_f1"] - b, 4)
            for h, b in zip(r35["history"], rep["val_macro_f1_per_epoch"], strict=True)
        ],
        "ci_100_unavailable": "P2's 100 %, 4-epoch val_probs.npz not shared: no paired interval",
        "optimizer_steps_ratio": r35["n_train"] / full_n,
    }
    return {"manifest_sha256": sha, "protocol": protocol, "runs": runs, "reported_100_4ep": rep,
            "effect": effect}  # fmt: skip


def table(res: dict, classes: list[str]) -> str:
    r35, r8, rep = res["runs"]["pct35_4ep"], res["runs"]["pct100_8ep"], res["reported_100_4ep"]
    ci = r35["macro_f1_ci_clip_bootstrap"]
    ci8 = r8["macro_f1_ci_clip_bootstrap"]
    lines = [
        "| Train data | Epochs | n train | Val macro-F1 (95 % clip CI) | Val acc | Source |",
        "|---|---|---|---|---|---|",
        f"| 35 % | 4 | {r35['n_train']:,} | **{r35['macro_f1']:.4f}** ({ci[0]:.3f}–{ci[1]:.3f}) | "
        f"{r35['accuracy']:.4f} | recomputed from val_probs.npz |",
        f"| 100 % | 4 | {rep['n_train']:,} | **{rep['val_macro_f1']:.3f}** (—) | "
        f"{rep['val_acc']:.3f} | "
        "P2 reported (predictions not shared) |",
        f"| Δ (35 % − 100 %), controlled | 4 | | **{res['effect']['delta_macro_f1']:+.3f}** | "
        f"{res['effect']['delta_accuracy']:+.3f} | |",
        f"| 100 % (final model, reference only) | 8 | {r8['n_train']:,} | {r8['macro_f1']:.4f} "
        f"({ci8[0]:.3f}–{ci8[1]:.3f}) | {r8['accuracy']:.4f} | recomputed; longer schedule |",
        "",
        "| Class | n | 35 %·4 ep P | R | F1 | 100 %·8 ep F1 (reference) |",
        "|---|---|---|---|---|---|",
    ]
    for c in classes:
        a, b = r35["per_class"][c], r8["per_class"][c]
        lines.append(f"| {c} | {a['support']:,} | {a['precision']:.3f} | {a['recall']:.3f} | "
                     f"{a['f1']:.3f} | {b['f1']:.3f} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def figure(res: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.team2.p1_final_figures import _style

    _style(plt)
    r35, r8, rep = res["runs"]["pct35_4ep"], res["runs"]["pct100_8ep"], res["reported_100_4ep"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ep = np.arange(1, 5)
    a.plot(ep, rep["val_macro_f1_per_epoch"], "-o", color=C_100, lw=2, ms=6)
    a.plot(ep, [h["val_macro_f1"] for h in r35["history"]], "-s", color=C_35, lw=2, ms=6)
    a.text(4.1, rep["val_macro_f1_per_epoch"][-1], "100 % train", color=C_INK, va="center")
    a.text(4.1, r35["history"][-1]["val_macro_f1"], "35 % train", color=C_INK, va="center")
    a.set_xlim(0.7, 4.9)
    a.set_xticks(ep)
    a.set_xlabel("epoch (same 4-epoch cosine schedule)")
    a.set_ylabel("val macro-F1")
    a.set_title("Learning curves (val, split v2)")

    # Points with intervals, not bars: the axis does not start at 0.
    lab = [
        "35 % train · 4 ep",
        "100 % train · 4 ep",
        "100 % train · 8 ep (final model, reference only)",
    ]
    vals = [r35["macro_f1"], rep["val_macro_f1"], r8["macro_f1"]]
    cis = [r35["macro_f1_ci_clip_bootstrap"], None, r8["macro_f1_ci_clip_bootstrap"]]
    cols = [C_35, C_100, C_REF]
    ys = [2, 1, 0]
    for y, v, ci, c in zip(ys, vals, cis, cols, strict=True):
        if ci:
            b.plot(ci, [y, y], color=c, lw=2.5, solid_capstyle="round")
        b.plot(v, y, "o", color=c, ms=9, mec="white", mew=2)
        b.text((ci[1] if ci else v) + 0.004, y, f"{v:.3f}", va="center", color=C_INK)
        b.text(0.762, y + 0.3, lab[2 - y], color=C_INK, fontsize=9)
    d = res["effect"]["delta_macro_f1"]
    b.annotate("", xy=(vals[0], 1.58), xytext=(vals[1], 1.58),
               arrowprops={"arrowstyle": "<->", "color": C_INK, "lw": 1})  # fmt: skip
    b.text((vals[0] + vals[1]) / 2, 1.64, f"Δ {d:+.3f} (controlled)", ha="center", va="bottom",
           color=C_INK,
           fontsize=9)  # fmt: skip
    b.axhline(0.6, color="#BBBBBB", lw=0.8, ls="--")
    b.set_yticks([])
    b.set_xlim(0.76, 0.885)
    b.set_ylim(-0.4, 2.55)
    b.grid(axis="y", visible=False)
    b.set_xlabel("val macro-F1 (line: 95 % clip bootstrap)")
    b.set_title("Final epoch")
    fig.suptitle("MViTv2-S, head-blurred, seed 0: effect of 35 % of the training data",
                 fontsize=11)  # fmt: skip
    fig.text(0.01, -0.04, "100 % · 4 ep is P2's reported number (predictions not shared: no "
             "interval). 100 % · 8 ep is the final model, a longer schedule: reference only.",
             fontsize=8, color="#555555")  # fmt: skip
    path = out / "p2_data_size_ablation.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="DATA_ROOT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="configs/actions/p2_data_size.yaml")
    p.add_argument("--figure", action="store_true")
    a = p.parse_args(argv)
    cfg = load_cfg(a.config)
    classes = yaml.safe_load(Path("configs/actions/stgcn_pose.yaml").read_text())["classes"]
    sha = yaml.safe_load(Path("configs/actions/data_gate.yaml").read_text())["dataset"][
        "manifest_v2_sha256"
    ]
    res = ablation(cfg, a.root, classes, sha)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "p2_data_size.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (a.out / "p2_data_size_table.md").write_text(table(res, classes), encoding="utf-8")
    if a.figure:
        print(figure(res, a.out))
    print(json.dumps({"protocol_ok": res["protocol"]["ok"], **res["effect"]}, indent=1))


if __name__ == "__main__":
    main()
