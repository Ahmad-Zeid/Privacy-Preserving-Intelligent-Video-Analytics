import json

import numpy as np
import pytest
import yaml

from behavior.actions import test_compare as tc

CLASSES = ["pick_up", "put_down", "carry", "transfer", "enter", "exit", "sit_down", "stand_up"]


def make(tmp_path, n=160):
    rng = np.random.default_rng(0)
    clips = [f"2018-03-0{1 + i % 8}.10-00-00.10-05-00.school.G{300 + i % 8}" for i in range(n)]
    ids = [f"s{i:05d}" for i in range(n)]
    y = np.arange(n) % 8
    man = tmp_path / "m.jsonl"
    man.write_text(
        "".join(
            json.dumps(
                {"sample_id": s, "split": "test", "video": f"meva/{c}.r13.avi", "label": CLASSES[t]}
            )
            + "\n"
            for s, c, t in zip(ids, clips, y, strict=True)
        )
    )
    final = tmp_path / "final"
    for run in ("W32-s0", "W32-s1", "W32-s2"):
        p = rng.dirichlet(np.ones(8), n)
        p[np.arange(n), y] += 0.5
        (final / run).mkdir(parents=True)
        np.savez(
            final / run / "test_probs.npz",
            sample_ids=np.array(ids),
            probs=p / p.sum(1, keepdims=True),
            labels=y,
            empty=np.zeros(n, bool),
            classes=np.array(CLASSES),
            height_bins=np.array(["<50", ">=200"] * (n // 2)),
            window_ends=np.zeros(n),
        )
    (final / "final.json").write_text(json.dumps({"summary": {}}))
    p2 = tmp_path / "p2"
    p2.mkdir()
    keep = np.arange(1, n)  # P2 misses one window: shared n = n - 1
    q = rng.dirichlet(np.ones(8), n)[keep]
    q[np.arange(len(keep)), y[keep]] += 0.8
    np.savez(
        p2 / "test_probs.npz",
        sample_id=np.array(ids)[keep],
        label=y[keep],
        probs=(q / q.sum(1, keepdims=True)).astype(np.float32),
        classes=np.array(CLASSES),
    )
    return final, p2, man, set(clips[:2])


def test_shared_full_set_and_sensitivity(tmp_path, monkeypatch):
    final, p2, man, golden = make(tmp_path)
    monkeypatch.setattr(tc, "require_frozen", lambda cfg: None)
    monkeypatch.setattr(tc, "deliberate_clips", lambda p: {sorted(golden)[0]})
    gfile = tmp_path / "golden.txt"
    gfile.write_text("\n".join(sorted(golden)))
    monkeypatch.setattr(tc, "GOLDEN_CLIPS", gfile)
    cfg = yaml.safe_load(tc.FINAL_CFG.read_text())
    cfg["bootstrap"] = {"n": 50, "seed": 0, "level": 0.95}
    res = tc.compare(cfg, final, p2, man)
    s0 = res["seeds"]["W32-s0"]
    assert s0["shared"]["n"] == 159 and s0["keypoint_full_set"]["n"] == 160
    assert res["mvitv2_s_full_set"]["n"] == 159
    assert s0["shared"]["weight_keypoint"] == cfg["frozen_fusion_weights"]["mvitv2_s"]["W32-s0"]
    gs = s0["shared"]["fused"]["golden_sensitivity"]
    assert gs["all"]["n"] > gs["without_deliberate"]["n"] > gs["without_golden"]["n"]
    cm = np.array(s0["shared"]["keypoint"]["per_class"]["confusion"])
    assert cm.shape == (8, 9) and cm.sum() == 159
    assert set(res["summary"]) >= {"shared_fused_macro_f1", "mvitv2_s_full_set_macro_f1"}


def test_refuses_before_0010_is_accepted(tmp_path):
    final, p2, man, _ = make(tmp_path)
    cfg = yaml.safe_load(tc.FINAL_CFG.read_text())
    with pytest.raises(PermissionError):
        tc.compare(cfg, final, p2, man)
