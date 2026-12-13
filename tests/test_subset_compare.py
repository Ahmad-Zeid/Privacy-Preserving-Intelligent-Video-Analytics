"""Qwen3-VL matched-subset comparison on synthetic saved predictions (no downloads)."""

import csv

import numpy as np
import pytest
import yaml
from test_test_compare import CLASSES, make

from behavior.actions import subset_compare as sc


def _qwen(tmp_path, ids, labels, preds):
    path = tmp_path / "qwen.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "pred"])
        w.writerows(zip(ids, labels, preds, strict=True))
    return path


def _cfg():
    return yaml.safe_load(open("configs/actions/p1_final.yaml"))


def test_four_models_on_the_same_subset(tmp_path, monkeypatch):
    final, p2, man, _ = make(tmp_path)
    monkeypatch.setattr(sc, "require_frozen", lambda cfg: None)
    ids = [f"s{i:05d}" for i in range(0, 160, 2)]  # s00000 is missing from P2's file
    y = [CLASSES[int(s[1:]) % 8] for s in ids]
    preds = [lab if i % 4 else "not a class" for i, lab in enumerate(y)]
    res = sc.compare_subset(_cfg(), final, p2, _qwen(tmp_path, ids, y, preds), man)
    r = res["seeds"]["W32-s0"]
    assert res["n_subset"] == 80 and r["n"] == 79 and r["missing_from_keypoint_or_rgb"] == 1
    assert {"keypoint", "mvitv2_s", "fused", "qwen3_vl"} <= set(r)
    assert r["qwen3_vl"]["n_abstained"] == 19  # every 4th prediction unparseable, minus s00000
    assert r["qwen3_vl"]["accuracy"] == pytest.approx(60 / 79)
    assert set(res["summary"]) == {
        f"{m}_macro_f1" for m in ("keypoint", "mvitv2_s", "fused", "qwen3_vl")
    }


def test_refuses_wrong_labels_or_foreign_ids(tmp_path, monkeypatch):
    final, p2, man, _ = make(tmp_path)
    monkeypatch.setattr(sc, "require_frozen", lambda cfg: None)
    with pytest.raises(ValueError, match="labels differ"):
        sc.compare_subset(_cfg(), final, p2, _qwen(tmp_path, ["s00001"], ["exit"], ["exit"]), man)
    with pytest.raises(ValueError, match="not test windows"):
        sc.compare_subset(_cfg(), final, p2, _qwen(tmp_path, ["x"], ["exit"], ["exit"]), man)


def test_npz_with_probs(tmp_path):
    p = np.eye(8)[[0, 3]]
    np.savez(tmp_path / "q.npz", sample_id=np.array(["a", "b"]), label=np.array([0, 3]), probs=p,
             classes=np.array(CLASSES))  # fmt: skip
    ids, y, pred = sc.load_qwen(tmp_path / "q.npz", CLASSES)
    assert ids == ["a", "b"] and y.tolist() == [0, 3] and pred.tolist() == [0, 3]


def test_refuses_before_0010_without_independent_mode(tmp_path):
    final, p2, man, _ = make(tmp_path)
    with pytest.raises(PermissionError):
        sc.compare_subset(_cfg(), final, p2, _qwen(tmp_path, ["s00001"], ["put_down"], [""]), man)
