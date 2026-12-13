"""P2 data-size ablation check on tiny synthetic run folders (no downloads)."""

import csv
import hashlib
import json

import numpy as np
import pytest

from evaluation.team2 import p2_data_size as ds

CLASSES = ["a", "b"]


def _run(path, ids, labels, probs, n_train, cfg):
    path.mkdir(parents=True)
    np.savez(path / "val_probs.npz", sample_id=np.array(ids), label=np.array(labels),
             probs=np.array(probs, np.float32), classes=np.array(CLASSES))  # fmt: skip
    pred = np.array(probs).argmax(1)
    f1 = ds.macro_f1(np.array(labels), pred, 2)
    (path / "metrics.json").write_text(json.dumps({
        "model": "mvit_v2_s", "best_epoch": cfg["epochs"] - 1, "val_macro_f1": round(f1, 4),
        "n_train": n_train, "n_val": len(ids), "config": cfg}))  # fmt: skip
    with open(path / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_macro_f1", "val_acc", "lr", "minutes"])
        for e in range(cfg["epochs"]):
            w.writerow([e, 1.0, 0.5 + 0.1 * e, 0.5, 1e-4, 1.0])


def _setup(tmp_path, fraction=0.35, seed=0):
    ids = [f"w{i}" for i in range(8)]
    labels = [0, 1] * 4
    man = tmp_path / "manifests" / "m.jsonl"
    man.parent.mkdir(parents=True)
    man.write_text("".join(json.dumps({"sample_id": s, "split": "val", "label": CLASSES[y],
                                       "video": f"meva/c{i // 2}.r13.avi"}) + "\n"
                           for i, (s, y) in enumerate(zip(ids, labels, strict=True))))  # fmt: skip
    base = {"batch_size": 8, "lr": 1e-4, "weight_decay": 0.05, "seed": 0, "blur": "team1",
            "no_pretrained": False, "eval_test": False}  # fmt: skip
    good = [[0.9, 0.1] if y == 0 else [0.2, 0.8] for y in labels]
    _run(tmp_path / "full", ids, labels, good, 100, {**base, "epochs": 8, "train_fraction": 1.0})
    _run(tmp_path / "p35", ids, labels, good[:-1] + [[0.7, 0.3]], int(100 * fraction),
         {**base, "epochs": 4, "train_fraction": fraction, "seed": seed})  # fmt: skip
    cfg = {"runs": {"pct35_4ep": "p35", "pct100_8ep": "full"}, "manifest": "manifests/m.jsonl",
           "reported_pct100_4ep": {"epochs": 4, "blur": "team1", "seed": 0, "n_train": 100,
                                   "val_macro_f1": 0.95, "val_acc": 0.95,
                                   "val_macro_f1_per_epoch": [0.8, 0.9, 0.93, 0.95]},
           "must_match": ["batch_size", "lr", "weight_decay", "seed", "blur", "no_pretrained"],
           "bootstrap": {"n": 50, "seed": 0, "level": 0.95}}  # fmt: skip
    return cfg, hashlib.sha256(man.read_bytes()).hexdigest()


def test_controlled_ablation_recomputed(tmp_path):
    cfg, sha = _setup(tmp_path)
    res = ds.ablation(cfg, tmp_path, CLASSES, sha)
    assert res["protocol"]["ok"]
    r35 = res["runs"]["pct35_4ep"]
    assert r35["matches_reported"] and all(r35["checks"].values())
    assert r35["accuracy"] == pytest.approx(7 / 8)
    assert res["effect"]["delta_macro_f1"] == pytest.approx(r35["macro_f1"] - 0.95)
    assert "Δ (35 % − 100 %)" in ds.table(res, CLASSES)


def test_protocol_flags_a_different_seed(tmp_path):
    cfg, sha = _setup(tmp_path, seed=1)
    assert not ds.ablation(cfg, tmp_path, CLASSES, sha)["protocol"]["ok"]


def test_refuses_another_manifest(tmp_path):
    cfg, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="pinned manifest"):
        ds.ablation(cfg, tmp_path, CLASSES, "0" * 64)
