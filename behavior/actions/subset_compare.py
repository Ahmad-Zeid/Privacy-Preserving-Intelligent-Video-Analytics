"""All four action models on P2's balanced Qwen3-VL test subset, from saved predictions only.

    python -m behavior.actions.subset_compare --final FINAL_DIR --p2 P2_DIR --qwen QWEN_FILE \\
        --manifest MANIFEST --out OUT [--independent]

Qwen3-VL-4B (zero-shot, P2) is run on a class-balanced sample of the test split, not on all of it.
The fair comparison is therefore on exactly that sample: keypoint ST-GCN (each frozen seed), RGB
MViTv2-S, their fusion at the frozen weight and Qwen3-VL, every model on the same windows. Full-test
numbers of the first three stay in test_compare.json; they are never mixed with these.

QWEN_FILE is P2's delivery: .npz, .csv or .jsonl with `sample_id`, `label` and either `pred` (class
name or index) or `probs` (rows in P1's class order). A missing or unknown prediction counts as an
abstention (wrong), as an empty skeleton does for the keypoint model. Every sample id must be a test
window of manifest v2 and every label must equal the manifest's, or the comparison refuses.
Nothing is scored again and nothing is tuned: keypoint and fused predictions come from the
final evaluation's test_probs.npz, RGB from P2's test_probs.npz.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from behavior.actions.final_eval import clip_bootstrap, clip_of, mean_sd, require_frozen
from behavior.actions.fusion import _load, fuse
from behavior.actions.metrics import macro_f1
from behavior.actions.test_compare import FINAL_CFG, per_class
from behavior.actions.val_compare import paired_diff


def _cls(v, classes: list[str]) -> int:
    s = str(v).strip()
    if s in classes:
        return classes.index(s)
    try:
        i = int(float(s))
    except ValueError:
        return -1
    return i if 0 <= i < len(classes) else -1


def load_qwen(path: Path, classes: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(sample ids, true labels, predictions; -1 = no valid prediction)."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        ids = [str(s) for s in z["sample_ids" if "sample_ids" in z.files else "sample_id"]]
        lab = z["labels" if "labels" in z.files else "label"]
        if "probs" in z.files:
            if "classes" in z.files and [str(c) for c in z["classes"]] != classes:
                raise ValueError(f"{path}: class order differs from P1's")
            pred = z["probs"].argmax(1)
        else:
            pred = [_cls(p, classes) for p in z["pred"]]
        lab = [_cls(v, classes) for v in lab]
    else:
        if path.suffix == ".jsonl":
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln]
        else:
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        ids = [str(r["sample_id"]) for r in rows]
        lab = [_cls(r["label"], classes) for r in rows]
        pred = [_cls(r.get("pred", ""), classes) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate sample ids")
    return ids, np.asarray(lab, int), np.asarray(pred, int)


def _split_rows(manifest: Path, split: str) -> dict[str, tuple[str, str]]:
    out = {}
    for ln in Path(manifest).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["split"] == split:
                out[r["sample_id"]] = (r["label"], clip_of(r["video"]))
    return out


def _probs_by_id(z) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    ids = {str(s): i for i, s in enumerate(z["sample_ids"].tolist())}
    empty = z["empty"] if "empty" in z["files"] else np.zeros(len(ids), bool)
    return ids, z["probs"], np.asarray(empty, bool)


def _summary(y, pred, clips, classes, boot) -> dict:
    k = len(classes)
    return {
        "macro_f1": macro_f1(y, pred, k),
        "accuracy": float((y == pred).mean()),
        "macro_f1_ci_clip_bootstrap": clip_bootstrap(y, pred, clips, k, **boot),
        "n_abstained": int((pred < 0).sum()),
        "per_class": per_class(y, pred, k),
    }


def compare_subset(
    cfg: dict, final_dir: Path, p2: Path, qwen: Path, manifest: Path, split: str = "test"
) -> dict:
    """split test: FINAL_DIR is a final evaluation (gated by 0010). split val: FINAL_DIR is the
    study folder with W32-s*/val_probs.npz (no test data read)."""
    if split == "test":
        require_frozen(cfg)
    rgb = _load(p2 / f"{split}_probs.npz")
    classes = [str(c) for c in rgb["classes"]]
    ids, yq, pq = load_qwen(qwen, classes)
    test = _split_rows(manifest, split)
    unknown = [s for s in ids if s not in test]
    if unknown:
        raise ValueError(f"{len(unknown)} Qwen sample ids are not {split} windows of the manifest")
    wrong = [s for s, y in zip(ids, yq, strict=True) if y < 0 or classes[y] != test[s][0]]
    if wrong:
        raise ValueError(f"{len(wrong)} Qwen labels differ from the manifest, e.g. {wrong[:3]}")
    boot, name = cfg["bootstrap"], cfg["fuse_with"]
    ib, prb, eb = _probs_by_id(rgb)
    res: dict = {
        "split": split,
        "qwen_file": str(qwen),
        "n_subset": len(ids),
        "subset_class_counts": {c: int((yq == i).sum()) for i, c in enumerate(classes)},
        "seeds": {},
    }
    for run in cfg["selected"]["runs"]:
        ia, pra, ea = _probs_by_id(_load(final_dir / run / f"{split}_probs.npz"))
        keep = [j for j, s in enumerate(ids) if s in ia and s in ib]
        sid = [ids[j] for j in keep]
        a = np.array([ia[s] for s in sid], int)
        b = np.array([ib[s] for s in sid], int)
        y, clips = yq[keep], [test[s][1] for s in sid]
        w = cfg["frozen_fusion_weights"][name][run]
        preds = {
            "keypoint": np.where(ea[a], -1, pra[a].argmax(1)),
            name: np.where(eb[b], -1, prb[b].argmax(1)),
            "fused": np.where(ea[a] & eb[b], -1, fuse(pra[a], prb[b], w).argmax(1)),
            "qwen3_vl": pq[keep],
        }
        k = len(classes)
        r = {
            "n": len(sid),
            "missing_from_keypoint_or_rgb": len(ids) - len(sid),
            "weight_keypoint": w,
        }
        r.update({m: _summary(y, p, clips, classes, boot) for m, p in preds.items()})
        for m in ("keypoint", name, "fused"):
            r[f"qwen3_vl_minus_{m}"] = paired_diff(y, preds[m], preds["qwen3_vl"], clips, k, **boot)
        res["seeds"][run] = r
    s = res["seeds"].values()
    res["summary"] = {
        f"{m}_macro_f1": mean_sd([r[m]["macro_f1"] for r in s])
        for m in ("keypoint", name, "fused", "qwen3_vl")
    }
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--p2", type=Path, required=True)
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--independent", action="store_true", help="P1's documented independent mode (0010)"
    )
    a = p.parse_args(argv)
    cfg = yaml.safe_load(FINAL_CFG.read_text())
    rec = None
    if a.independent and a.split == "test":
        from behavior.actions import independent_eval as ie

        cfg, rec = ie.activate(cfg, FINAL_CFG.parents[2])
    res = compare_subset(cfg, a.final, a.p2, a.qwen, a.manifest, a.split)
    if rec:
        res["independent_mode"] = {k: v for k, v in rec.items() if not k.startswith("_")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"qwen_subset_compare_{a.split}.json").write_text(
        json.dumps(res, indent=1), encoding="utf-8"
    )
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
