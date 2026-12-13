"""Test-split comparison of the frozen keypoint model, P2's RGB model and their fusion, from saved
probabilities only (no model is scored here; each was scored on test once).

    python -m behavior.actions.test_compare --final FINAL_DIR --p2 P2_DIR --manifest MANIFEST \
        --out OUT [--figures]

FINAL_DIR is one finished `final_eval` run (final.json with a summary, W32-s{0,1,2}/test_probs.npz);
P2_DIR holds P2's test_probs.npz (`mvit_train.py --eval-test`). Refuses to run unless decision 0010
is Accepted and the fusion weight is frozen (`require_frozen`). The fusion weight is the frozen one
(p1_final.yaml `frozen_fusion_weights`), never re-chosen here.

Per keypoint seed:
- **shared**: the windows both models scored (matched by sample_id; labels must agree). Keypoint,
  RGB and fused: macro-F1 with a clip-bootstrap interval, accuracy, per class (precision, recall,
  F1, confusion matrix), per person-height bin, per site; paired clip-bootstrap differences.
- **full set**: each model alone on every test window it scored (keypoint: per seed; RGB: once).
- **golden-overlap sensitivity** (decision 0010 rule 3): macro-F1 on all windows, without the two
  hand-picked event clips, and without any of decision 0008's golden clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from behavior.actions.final_eval import (
    clip_of,
    deliberate_clips,
    mean_sd,
    report,
    require_frozen,
)
from behavior.actions.fusion import _load, fuse, load_aligned
from behavior.actions.metrics import macro_f1
from behavior.actions.val_compare import paired_diff

ROOT = Path(__file__).resolve().parents[2]
FINAL_CFG = ROOT / "configs" / "actions" / "p1_final.yaml"
GOLDEN_CLIPS = ROOT / "data" / "splits" / "golden_clips.txt"


def per_class(y: np.ndarray, pred: np.ndarray, k: int) -> dict:
    """Precision, recall, F1 per class and the confusion matrix (rows true, columns predicted; an
    abstention, pred -1, counts as wrong and is its own last column)."""
    cm = np.zeros((k, k + 1), int)
    for t, p in zip(y, pred, strict=True):
        cm[t, p if p >= 0 else k] += 1
    tp = np.diag(cm[:, :k]).astype(float)
    col = cm[:, :k].sum(0)
    prec = np.divide(tp, col, out=np.zeros(k), where=col > 0)
    n = cm.sum(1)
    rec = np.divide(tp, n, out=np.zeros(k), where=n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=prec + rec > 0)
    return {
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "support": n.tolist(),
        "confusion": cm.tolist(),
    }


def sensitivity(y, pred, clips, k: int, deliberate: set[str], golden: set[str]) -> dict:
    clips = np.asarray(clips)
    out = {}
    for name, drop in (
        ("all", set()),
        ("without_deliberate", deliberate),
        ("without_golden", golden),
    ):
        keep = ~np.isin(clips, sorted(drop))
        out[name] = {
            "n": int(keep.sum()),
            "n_clips": int(len(np.unique(clips[keep]))),
            "macro_f1": macro_f1(y[keep], pred[keep], k) if keep.any() else None,
        }
    return out


def _pred(p, empty):
    pred = p.argmax(1)
    pred[np.asarray(empty, bool)] = -1
    return pred


def full_set(z: dict, clip_map: dict, heights: dict, deliberate, golden, boot) -> dict:
    ids = [str(s) for s in z["sample_ids"].tolist()]
    classes = [str(c) for c in z["classes"]]
    y = np.asarray(z["labels"], int)
    empty = z["empty"] if "empty" in z["files"] else np.zeros(len(y), bool)
    pred = _pred(z["probs"], empty)
    clips = [clip_map[s] for s in ids]
    h = [heights.get(s, "unknown") for s in ids]
    k = len(classes)
    return {
        **report(y, pred, classes, h, clips, deliberate, boot),
        "per_class": per_class(y, pred, k),
        "golden_sensitivity": sensitivity(y, pred, clips, k, deliberate, golden),
    }


def compare(cfg: dict, final_dir: Path, p2: Path, manifest: Path) -> dict:
    require_frozen(cfg)
    fin = json.loads((final_dir / "final.json").read_text())
    if "summary" not in fin:
        raise SystemExit(f"{final_dir}: the final evaluation did not finish")
    clip_map = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["split"] == "test":
                clip_map[r["sample_id"]] = clip_of(r["video"])
    deliberate = deliberate_clips(ROOT / cfg["golden_events"])
    golden = set(GOLDEN_CLIPS.read_text().split())
    boot = cfg["bootstrap"]
    name = cfg["fuse_with"]
    out: dict = {
        "final_dir": str(final_dir),
        "p2": str(p2),
        "fuse_with": name,
        "seeds": {},
        "golden_clips": len(golden),
        "deliberate_clips": sorted(deliberate),
    }
    heights_any: dict = {}
    for run in cfg["selected"]["runs"]:
        za = _load(final_dir / run / "test_probs.npz")
        heights = dict(
            zip([str(s) for s in za["sample_ids"]], za["height_bins"].tolist(), strict=True)
        )
        heights_any.update(heights)
        w = cfg["frozen_fusion_weights"][name][run]
        pa, pb, y, classes, (ea, eb), dropped = load_aligned(final_dir / run, p2, "test")
        ib = {str(s) for s in _load(p2 / "test_probs.npz")["sample_ids"].tolist()}
        ids = [str(s) for s in za["sample_ids"].tolist() if str(s) in ib]
        clips, h, k = [clip_map[s] for s in ids], [heights[s] for s in ids], len(classes)
        preds = {
            "keypoint": _pred(pa, ea),
            name: _pred(pb, eb),
            "fused": _pred(fuse(pa, pb, w), ea & eb),
        }
        shared = {"n": int(len(y)), "dropped": dropped, "weight_keypoint": w}
        for m, pr in preds.items():
            shared[m] = {
                **report(y, pr, classes, h, clips, deliberate, boot),
                "per_class": per_class(y, pr, k),
                "golden_sensitivity": sensitivity(y, pr, clips, k, deliberate, golden),
            }
        shared[f"{name}_minus_keypoint"] = paired_diff(
            y, preds["keypoint"], preds[name], clips, k, **boot
        )
        shared["fused_minus_keypoint"] = paired_diff(
            y, preds["keypoint"], preds["fused"], clips, k, **boot
        )
        shared[f"fused_minus_{name}"] = paired_diff(
            y, preds[name], preds["fused"], clips, k, **boot
        )
        out["seeds"][run] = {
            "shared": shared,
            "keypoint_full_set": full_set(za, clip_map, heights, deliberate, golden, boot),
        }
    out[f"{name}_full_set"] = full_set(
        _load(p2 / "test_probs.npz"), clip_map, heights_any, deliberate, golden, boot
    )
    s = out["seeds"].values()
    out["summary"] = {
        **{
            f"shared_{m}_macro_f1": mean_sd([r["shared"][m]["macro_f1"] for r in s])
            for m in ("keypoint", name, "fused")
        },
        "keypoint_full_set_macro_f1": mean_sd([r["keypoint_full_set"]["macro_f1"] for r in s]),
        f"{name}_full_set_macro_f1": out[f"{name}_full_set"]["macro_f1"],
    }
    return out


def figures(res: dict, classes: list[str], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.team2.p1_final_figures import C_FUS, C_INK, C_KP, C_RGB, _style

    _style(plt)
    name = res["fuse_with"]
    sh = res["seeds"]["W32-s0"]["shared"]
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (m, title) in zip(
        axes,
        (("keypoint", "Keypoint W32-s0"), (name, "RGB (P2)"), ("fused", "Fused (w = 0.5)")),
        strict=True,
    ):
        cm = np.asarray(sh[m]["per_class"]["confusion"], float)
        rows = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes) + 1), [*classes, "abstain"], rotation=60, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.grid(False)
        for i in range(rows.shape[0]):
            for j in range(rows.shape[1]):
                if cm[i, j]:
                    ax.text(
                        j,
                        i,
                        int(cm[i, j]),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if rows[i, j] > 0.55 else C_INK,
                    )
        ax.set_title(f"{title}: test, shared windows (n={sh['n']})")
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true")
    paths.append(out_dir / "p1_test_confusion.png")
    fig.savefig(paths[-1])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    sm = res["summary"]
    bars = [
        ("Keypoint (shared)", sm["shared_keypoint_macro_f1"]["mean"], C_KP),
        ("RGB (shared)", sm[f"shared_{name}_macro_f1"]["mean"], C_RGB),
        ("Fused (shared)", sm["shared_fused_macro_f1"]["mean"], C_FUS),
        ("Keypoint (full set)", sm["keypoint_full_set_macro_f1"]["mean"], C_KP),
        ("RGB (full set)", sm[f"{name}_full_set_macro_f1"], C_RGB),
    ]
    for i, (lab, v, c) in enumerate(bars):
        ax.barh(i, v, color=c, height=0.6, alpha=1.0 if "shared" in lab else 0.55)
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", color=C_INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("test macro-F1 (keypoint: mean of 3 seeds)")
    ax.set_title("Test macro-F1: shared windows and each model's full set")
    paths.append(out_dir / "p1_test_models.png")
    fig.savefig(paths[-1])
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--p2", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(FINAL_CFG.read_text())
    res = compare(cfg, a.final, a.p2, a.manifest)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "test_compare.json").write_text(json.dumps(res, indent=1, default=str))
    if a.figures:
        classes = [str(c) for c in _load(a.p2 / "test_probs.npz")["classes"]]
        print(figures(res, classes, a.out))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
