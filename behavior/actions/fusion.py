"""Late fusion of the keypoint model (P1) and the RGB model (P2): a weighted average of class
probabilities, with the weight picked on validation and reported on test.

python -m behavior.actions.fusion --a runs/stgcn --b runs/mvitv2 --out runs/fusion

Each run folder holds val_probs.npz and test_probs.npz (sample_ids, window_ends, probs, labels,
classes), as written by train.py; P2's RGB run must write the same file format. Checks: identical
class list and order; samples matched by id; when both files carry window_ends, the two models must
have scored the same window (within half a frame); rows must be probabilities; labels must agree.
Samples only one model scored are dropped and counted, and both single models are reported on the
same matched samples as the fusion, so the comparison is fair. The weight is chosen on val only.
Rows a model flags `empty` (no skeleton; uniform probabilities) count as that model abstaining
(wrong) in its single-model score; in the fusion they add nothing, so the other model decides.

In the pipeline (behavior.run --rgb-scores) the same weighted average is applied per person and
time: `fuse_action_scores` pairs each keypoint score with the RGB score of the same person track at
the nearest time (within `tol_s`), with the weight frozen on val in configs/actions/p1_final.yaml
(`pipeline_weight`; refused while it is not frozen). Per-person scores travel as JSONL, one line
per scored window: {"track_id": 3, "t": 12.4, "probs": {"<class>": p, ...}}
(`write_action_scores` / `read_action_scores`), so P2's RGB inference can hand its scores over
without either side importing the other's model code.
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


def _check_probs(p: np.ndarray, name: str) -> None:
    if p.ndim != 2 or (p < -1e-6).any() or not np.allclose(p.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"{name}: expected class probabilities (rows >= 0 summing to 1)")


def _load(path: Path) -> dict:
    """A probs file as a dict; P2's mvit_train.py names the keys sample_id / label."""
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    for ours, theirs in (("sample_ids", "sample_id"), ("labels", "label")):
        if ours not in d and theirs in d:
            d[ours] = d.pop(theirs)
    d["files"] = list(d)
    return d


def load_aligned(dir_a: Path, dir_b: Path, split: str, window_tol_s: float = 0.05):
    a, b = _load(dir_a / f"{split}_probs.npz"), _load(dir_b / f"{split}_probs.npz")
    if [str(c) for c in a["classes"]] != [str(c) for c in b["classes"]]:
        raise ValueError("the two models use different class lists (names or order)")
    _check_probs(a["probs"], f"{dir_a}/{split}")
    _check_probs(b["probs"], f"{dir_b}/{split}")
    ib = {str(s): i for i, s in enumerate(b["sample_ids"].tolist())}
    keep = [i for i, s in enumerate(a["sample_ids"].tolist()) if str(s) in ib]
    idx_b = [ib[str(a["sample_ids"][i])] for i in keep]
    if not np.array_equal(a["labels"][keep], b["labels"][idx_b]):
        raise ValueError("the two models disagree on the true label of a matched sample")
    if "window_ends" in a["files"] and "window_ends" in b["files"]:
        gap = np.abs(a["window_ends"][keep] - b["window_ends"][idx_b])
        if (gap > window_tol_s).any():
            raise ValueError(f"models scored different windows (max gap {gap.max():.2f} s)")
    dropped = {
        "only_a": len(a["sample_ids"]) - len(keep),
        "only_b": len(b["sample_ids"]) - len(keep),
    }
    classes = [str(c) for c in a["classes"]]
    empty = [
        z["empty"][i] if "empty" in z["files"] else np.zeros(len(i), bool)
        for z, i in ((a, keep), (b, idx_b))
    ]
    return a["probs"][keep], b["probs"][idx_b], a["labels"][keep], classes, empty, dropped


def run(dir_a: Path, dir_b: Path, out: Path) -> dict:
    pa, pb, y, classes, _, dropped_val = load_aligned(dir_a, dir_b, "val")
    w = choose_weight(pa, pb, y)
    pa, pb, y, _, (ea, eb), dropped_test = load_aligned(dir_a, dir_b, "test")
    k = len(classes)
    res = {
        "weight_a": w,
        "weight_chosen_on": "val",
        "n_test_matched": int(len(y)),
        "dropped": {"val": dropped_val, "test": dropped_test},
    }
    for name, p, e in (("a", pa, ea), ("b", pb, eb), ("fused", fuse(pa, pb, w), ea & eb)):
        pred = np.where(e, -1, p.argmax(1))  # -1 = abstained (empty skeleton), always wrong
        res[name] = {
            "macro_f1": macro_f1(y, pred, k),
            "per_class_accuracy": per_class_accuracy(y, pred, classes),
            "n_abstained": int(e.sum()),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ pipeline (per person, per time)

ActionScores = dict[int, list[tuple[float, dict[str, float]]]]  # as behavior.actions.predict


def write_action_scores(scores: ActionScores, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for pid, seq in sorted(scores.items()):
            for t, probs in seq:
                f.write(json.dumps({"track_id": int(pid), "t": float(t), "probs": probs}) + "\n")


def read_action_scores(path: Path) -> ActionScores:
    out: ActionScores = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        probs = {str(k): float(v) for k, v in r["probs"].items()}
        _check_probs(np.array([list(probs.values())]), f"{path}:{n}")
        out.setdefault(int(r["track_id"]), []).append((float(r["t"]), probs))
    for seq in out.values():
        seq.sort(key=lambda x: x[0])
    return out


def fuse_action_scores(a: ActionScores, b: ActionScores, w: float, tol_s: float) -> ActionScores:
    """w * a + (1 - w) * b per person track, each score of `a` paired with the score of `b` for the
    same person nearest in time (at most `tol_s` away). A window only one model scored keeps that
    model's probabilities (the other abstains, as `empty` rows offline). Both must use the same
    classes."""
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"fusion weight {w} is not in [0, 1]")
    out: ActionScores = {}
    for pid in sorted(set(a) | set(b)):
        sa, sb = a.get(pid, []), b.get(pid, [])
        used = set()
        tb = np.array([t for t, _ in sb], dtype=float)
        for t, pa in sa:
            j = int(np.argmin(np.abs(tb - t))) if len(tb) else -1
            if j >= 0 and abs(tb[j] - t) <= tol_s:
                pb = sb[j][1]
                if set(pa) != set(pb):
                    raise ValueError(
                        f"person {pid}: class lists differ {sorted(pa)} vs {sorted(pb)}"
                    )
                used.add(j)
                fused = {c: round(w * pa[c] + (1.0 - w) * pb[c], 4) for c in pa}
                out.setdefault(pid, []).append((t, fused))
            else:
                out.setdefault(pid, []).append((t, dict(pa)))
        for j, (t, pb) in enumerate(sb):
            if j not in used:
                out.setdefault(pid, []).append((t, dict(pb)))
        out[pid].sort(key=lambda x: x[0])
    return out


def pipeline_weight(final_cfg: dict, run: str) -> float:
    """The frozen weight of keypoint run `run` with P2's `fuse_with` model (decision 0010 rule 1:
    chosen on val and committed). Refuses while it is not frozen: no default weight exists."""
    name = final_cfg["fuse_with"]
    w = ((final_cfg.get("frozen_fusion_weights") or {}).get(name) or {}).get(run)
    if not isinstance(w, int | float):
        raise PermissionError(
            f"no frozen fusion weight for {run} with {name} in configs/actions/p1_final.yaml "
            "(frozen_fusion_weights); run the val check (SEQUENCE fusion) and commit its weights "
            "first"
        )
    return float(w)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", type=Path, required=True, help="keypoint model run folder")
    p.add_argument("--b", type=Path, required=True, help="RGB model run folder")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    r = run(a.a, a.b, a.out)
    print(
        json.dumps(
            {
                "weight_a": r["weight_a"],
                "dropped": r["dropped"],
                **{k: r[k]["macro_f1"] for k in ("a", "b", "fused")},
            }
        )
    )


if __name__ == "__main__":
    main()
