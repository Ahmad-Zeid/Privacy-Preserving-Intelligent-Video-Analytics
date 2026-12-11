"""Study checks and figures (behavior/actions/study_report.py) on a tiny synthetic study. CPU."""

import json

import numpy as np
import pytest

from behavior.actions.metrics import by_group, confusion, macro_f1, per_class_accuracy

CLASSES = ["pick_up", "put_down"]
BINS = ["<50", "50-100", "100-200", ">=200"]


def _run(d, seed, frames=32, variant=None, flip=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], 40)
    p = np.eye(2)[y] * 0.8 + 0.1
    p[rng.choice(80, 8, replace=False)] = [0.5, 0.5]
    p[:flip] = p[:flip, ::-1]
    pred = p.argmax(1)
    h = np.array(BINS * 20)
    name = f"W{frames}{'-' + variant if variant else ''}-s{seed}"
    rd = d / name
    rd.mkdir(parents=True)
    np.savez(rd / "val_probs.npz", sample_ids=np.array([f"w{i}" for i in range(80)]),
             window_ends=np.zeros(80), probs=p, labels=y, empty=np.zeros(80, bool),
             classes=np.array(CLASSES), height_bins=h)  # fmt: skip
    cond = {"macro_f1": macro_f1(y, pred, 2), "confusion_matrix": confusion(y, pred, 2).tolist(),
            "per_class_accuracy": per_class_accuracy(y, pred, CLASSES),
            "by_person_height": by_group(y, pred, h, CLASSES, min_n=1)}  # fmt: skip
    val = {"n": 80, "macro_f1": cond["macro_f1"], "accuracy": float((y == pred).mean()),
           "n_empty_abstained": 0, "per_class_accuracy": cond["per_class_accuracy"],
           "confusion_matrix": cond["confusion_matrix"],
           "by_person_height": by_group(y, pred, h, CLASSES)}  # fmt: skip
    (rd / "metrics.json").write_text(json.dumps(
        {"val": val, "best_epoch": 3, "seed": seed, "eval_test": False, "test": None}))  # fmt: skip
    conds = {c: cond for c in ("original", "pad_full", "central_k", "freeze")}
    (rd / "study_v2.json").write_text(json.dumps(
        {"frames": frames, "seed": seed, "best_epoch": 3, "conditions": conds}))  # fmt: skip
    return rd


def test_verify_recomputes_every_number_and_catches_a_wrong_file(tmp_path):
    from behavior.actions.study_report import verify_runs

    dirs = [_run(tmp_path, s) for s in range(3)]
    r = verify_runs(dirs)
    assert r["ok"] and r["same_windows_and_labels"] and len(r["runs"]) == 3
    m = json.loads((dirs[1] / "metrics.json").read_text())
    m["val"]["macro_f1"] += 0.01
    (dirs[1] / "metrics.json").write_text(json.dumps(m))
    (dirs[2] / "test_probs.npz").write_bytes(b"")
    r = verify_runs(dirs)
    assert not r["ok"]
    assert any("macro_f1" in p for p in r["runs"][1]["problems"])
    assert "test was scored" in r["runs"][2]["problems"]


def test_figures_and_summary(tmp_path):
    pytest.importorskip("matplotlib")
    from behavior.actions.study_report import figures, parse_run, summary

    assert parse_run("W16-crop-s1") == {"frames": 16, "variant": "crop", "seed": 1}
    assert parse_run("study_v2.json") is None
    for s in (0, 1, 2):
        _run(tmp_path, s)
    for s in (0, 1):
        for fr, v in ((16, None), (16, "crop"), (32, "crop")):
            _run(tmp_path, s, fr, v)
    S = summary(tmp_path)
    assert S["W32 base"]["original"]["sd"] == pytest.approx(
        np.std([S["W32 base"]["original"]["seeds"][s] for s in range(3)], ddof=1)
    )
    paths = figures(tmp_path, tmp_path / "fig")
    assert len(paths) == 4 and all(p.stat().st_size > 1000 for p in paths)
