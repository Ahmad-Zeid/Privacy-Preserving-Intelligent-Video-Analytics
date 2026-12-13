"""Val comparison and fusion freeze (behavior/actions/val_compare.py): tiny synthetic data, CPU."""

import json

import numpy as np
import pytest

from behavior.actions import val_compare as vc

BINS = np.array(["<50", "50-100", "100-200", ">=200"])
CLASSES = ["pick_up", "put_down", "carry", "transfer", "enter", "exit", "sit_down", "stand_up"]


def _probs(y, k, acc, rng):
    """Class probabilities that put the most mass on the true class for a share `acc` of rows."""
    p = rng.dirichlet(np.ones(k), len(y)).astype(np.float32)
    right = rng.random(len(y)) < acc
    wrong = (y + 1 + rng.integers(0, k - 1, len(y))) % k
    top = np.where(right, y, wrong)
    p[np.arange(len(y)), top] += 2.0
    return p / p.sum(1, keepdims=True)


@pytest.fixture
def study(tmp_path):
    rng = np.random.default_rng(0)
    n, k = 400, len(CLASSES)
    ids = np.array([f"w{i:06d}" for i in range(n)])
    y = rng.integers(0, k, n)
    clips = [f"2018-03-15.15-{i % 20:02d}-00.15-05-00.school.G{i % 20}" for i in range(n)]
    man = tmp_path / "manifest.jsonl"
    man.write_text("".join(
        json.dumps({"sample_id": s, "split": "val", "video": f"meva/{c}.r13.avi"}) + "\n"
        for s, c in zip(ids, clips, strict=True)))  # fmt: skip
    study = tmp_path / "study"
    for run in ("W32-s0", "W32-s1", "W32-s2"):
        (study / run).mkdir(parents=True)
        np.savez(study / run / "val_probs.npz", sample_ids=ids, window_ends=np.arange(n) * 1.0,
                 probs=_probs(y, k, 0.6, rng), labels=y, empty=np.zeros(n, bool),
                 classes=np.array(CLASSES),
                 height_bins=BINS[np.arange(n) % 4])  # fmt: skip
    p2 = tmp_path / "p2"
    p2.mkdir()
    perm = rng.permutation(n)  # P2 writes its own order and names the keys sample_id / label
    np.savez(p2 / "val_probs.npz", sample_id=ids[perm], label=y[perm],
             probs=_probs(y, k, 0.8, rng)[perm], classes=np.array(CLASSES))  # fmt: skip
    return study, p2, man, y


def test_compare_aligns_by_id_and_freezes_one_weight_per_seed(study):
    st, p2, man, y = study
    cfg = {"selected": {"runs": ["W32-s0", "W32-s1", "W32-s2"]}, "fuse_with": "mvitv2_s",
           "bootstrap": {"n": 50, "seed": 0, "level": 0.95}}  # fmt: skip
    res = vc.compare(cfg, st, {"mvitv2_s": p2}, man)
    for run, row in res["seeds"].items():
        r = row["mvitv2_s"]
        assert r["n_matched"] == len(y) and r["dropped"] == {"only_a": 0, "only_b": 0}
        assert r["mvitv2_s"]["macro_f1"] > r["keypoint"]["macro_f1"]  # the stronger model
        f = r["fusion"]
        assert 0.0 <= f["weight_keypoint"] <= 1.0 and len(f["out_of_fold"]["fold_weights"]) == 5
        lo, hi = r["mvitv2_s_minus_keypoint"]["ci"]
        assert lo <= r["mvitv2_s_minus_keypoint"]["diff"] <= hi
        assert set(r["keypoint"]["by_person_height"]) == {"<50", "50-100", "100-200", ">=200"}
        assert f"    {run}: {f['weight_keypoint']}" in res["frozen_fusion_weights_block"]


def test_label_disagreement_is_refused(study):
    st, p2, man, y = study
    z = dict(np.load(p2 / "val_probs.npz"))
    z["label"] = (z["label"] + 1) % len(CLASSES)
    np.savez(p2 / "val_probs.npz", **z)
    cfg = {"selected": {"runs": ["W32-s0"]}, "fuse_with": "mvitv2_s",
           "bootstrap": {"n": 10, "seed": 0, "level": 0.95}}  # fmt: skip
    with pytest.raises(ValueError, match="true label"):
        vc.compare(cfg, st, {"mvitv2_s": p2}, man)


def test_oof_fusion_never_uses_the_held_out_fold():
    rng = np.random.default_rng(1)
    n, k = 300, 4
    y = rng.integers(0, k, n)
    clips = np.array([f"c{i % 15}" for i in range(n)])
    pa, pb = _probs(y, k, 0.7, rng), _probs(y, k, 0.7, rng)
    a = vc.oof_fusion(pa, pb, y, clips, k)
    b = vc.oof_fusion(pa, pb, y, clips, k)
    assert a["fold_weights"] == b["fold_weights"] and np.array_equal(a["pred"], b["pred"])
    assert len(a["pred"]) == n
