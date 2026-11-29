"""Late fusion of the keypoint model (P1) and the RGB model (P2): a weighted average of class
probabilities, with the weight picked on validation and reported on test.

python -m behavior.actions.fusion --a runs/stgcn --b runs/mvitv2 --out runs/fusion

Each run folder holds val_probs.npz and test_probs.npz (sample_ids, probs, labels, classes), as
written by train.py. Both models must use the same class list; samples are matched by id.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from behavior.actions.metrics import macro_f1, per_class_accuracy

WEIGHT_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)


def fuse(p_a: np.ndarray, p_b: np.ndarray, w: float) -> np.ndarray:
    """w * p_a + (1 - w) * p_b. w = 1 is model A alone, w = 0 is model B alone."""
    return w * p_a + (1.0 - w) * p_b


def choose_weight(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, grid=WEIGHT_GRID) -> float:
    """The weight with the best macro-F1 (ties go to the weight closest to 0.5)."""
    k = p_a.shape[1]
    scores = [(macro_f1(y, fuse(p_a, p_b, w).argmax(1), k), -abs(w - 0.5), float(w)) for w in grid]
    return max(scores)[2]


def load_aligned(dir_a: Path, dir_b: Path, split: str):
    a, b = np.load(dir_a / f"{split}_probs.npz"), np.load(dir_b / f"{split}_probs.npz")
    if list(a["classes"]) != list(b["classes"]):
        raise ValueError("the two models use different class lists")
    ib = {s: i for i, s in enumerate(b["sample_ids"].tolist())}
    keep = [i for i, s in enumerate(a["sample_ids"].tolist()) if s in ib]
    idx_b = [ib[a["sample_ids"][i]] for i in keep]
    return a["probs"][keep], b["probs"][idx_b], a["labels"][keep], [str(c) for c in a["classes"]]


def run(dir_a: Path, dir_b: Path, out: Path) -> dict:
    pa, pb, y, classes = load_aligned(dir_a, dir_b, "val")
    w = choose_weight(pa, pb, y)
    pa, pb, y, _ = load_aligned(dir_a, dir_b, "test")
    k = len(classes)
    res = {"weight_a": w, "n_test": int(len(y))}
    for name, p in (("a", pa), ("b", pb), ("fused", fuse(pa, pb, w))):
        res[name] = {
            "macro_f1": macro_f1(y, p.argmax(1), k),
            "per_class_accuracy": per_class_accuracy(y, p.argmax(1), classes),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", type=Path, required=True, help="keypoint model run folder")
    p.add_argument("--b", type=Path, required=True, help="RGB model run folder")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    r = run(a.a, a.b, a.out)
    print(json.dumps({k: (v["macro_f1"] if isinstance(v, dict) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()
