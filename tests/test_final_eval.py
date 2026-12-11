"""P1 final evaluation (behavior/actions/final_eval.py) on tiny synthetic poses: the decision gate,
the val re-check, the test report and fusion with P2's probs file format. CPU, seconds."""

import json

import numpy as np
import pytest
import yaml
from test_actions import POSE, tiny_cfg, write_synthetic_poses

pytest.importorskip("torch")


def _decision(path, status):
    path.write_text(f"# 0010\n\n- **Status:** {status}\n")
    return str(path)


def _study(tmp_path, seeds=(0, 1)):
    from behavior.actions.train import train

    poses = tmp_path / "data" / "poses"
    write_synthetic_poses(poses)
    cfg = tiny_cfg(tmp_path, POSE)  # 30 epochs: the two synthetic classes are learned exactly
    for s in seeds:
        train(cfg, poses, tmp_path / "data" / "study" / f"W32-s{s}", seed=s, device="cpu")
    golden = tmp_path / "golden_events.csv"
    golden.write_text("clip,time,note,site,selection\nv36.avi,00:01,x,v,deliberate\n")
    return {
        "selected": {"study": "study", "runs": [f"W32-s{s}" for s in seeds]},
        "decision": _decision(tmp_path / "0010.md", "Accepted"),
        "manifest": "manifest.jsonl",
        "val_pose_dir": "poses",
        "test_pose_dir": "poses",
        "golden_events": str(golden),
        "bootstrap": {"n": 50, "seed": 0, "level": 0.95},
        "val_recheck_atol": 1e-5,
        "p2_runs": {"mvitv2_s": None, "qwen3_vl": None},
        "fuse_with": "mvitv2_s",
        "frozen_fusion_weights": {"mvitv2_s": {f"W32-s{s}": 0.5 for s in seeds}},
    }


def test_test_is_refused_until_decision_0010_is_accepted(tmp_path):
    from behavior.actions import final_eval as fe

    cfg = {"decision": _decision(tmp_path / "0010.md", "Proposed")}
    with pytest.raises(PermissionError, match="Proposed"):
        fe.run_final(cfg, tmp_path, tmp_path / "out")
    with pytest.raises(PermissionError, match="Proposed"):
        fe.extract_test_poses(cfg, tmp_path)
    (tmp_path / "bad.md").write_text("no status here")
    with pytest.raises(ValueError, match="Status"):
        fe.decision_status(tmp_path / "bad.md")
    real = yaml.safe_load(open("configs/actions/p1_final.yaml"))
    assert fe.decision_status(real["decision"]) in {"Proposed", "Accepted"}  # the file exists
    assert (
        real["frozen_fusion_weights"] is None or real["fuse_with"] in real["frozen_fusion_weights"]
    )


def test_rule_1_blocks_test_poses_until_the_fusion_weight_is_frozen(tmp_path):
    from behavior.actions import final_eval as fe

    cfg = {
        "decision": _decision(tmp_path / "0010.md", "Accepted"),
        "selected": {"runs": ["W32-s0", "W32-s1"]},
        "fuse_with": "mvitv2_s",
        "frozen_fusion_weights": None,
    }
    for fn in (
        lambda: fe.extract_test_poses(cfg, tmp_path),
        lambda: fe.run_final(cfg, tmp_path, tmp_path),
    ):
        with pytest.raises(PermissionError, match="rule 1"):
            fn()
    cfg["frozen_fusion_weights"] = {"mvitv2_s": {"W32-s0": 0.55}}  # one seed missing
    with pytest.raises(PermissionError, match="W32-s1"):
        fe.require_frozen(cfg)
    cfg["frozen_fusion_weights"]["mvitv2_s"]["W32-s1"] = 0.6
    fe.require_frozen(cfg)
    check = {"mvitv2_s": {"W32-s0": {"weight_keypoint": 0.55}, "W32-s1": {"weight_keypoint": 0.6}}}
    assert yaml.safe_load(fe.frozen_weights_yaml(check, "mvitv2_s")) == {
        "frozen_fusion_weights": {"mvitv2_s": {"W32-s0": 0.55, "W32-s1": 0.6}}
    }


def test_clip_helpers_and_bootstrap():
    from behavior.actions import final_eval as fe

    clip = "2018-03-11.13-55-00.14-00-00.school.G330"
    assert fe.clip_of(f"meva/{clip}.r13.avi") == clip and fe.site_of(clip) == "school"
    y = np.array([0, 0, 1, 1, 0, 1])
    clips = ["a", "a", "b", "b", "c", "c"]
    assert fe.clip_bootstrap(y, y.copy(), clips, 2, n=30) == [1.0, 1.0]
    lo, hi = fe.clip_bootstrap(y, np.array([0, 1, 1, 0, 0, 1]), clips, 2, n=200)
    assert 0.0 <= lo <= hi <= 1.0 and lo < hi


def test_split_manifest_keeps_one_split(tmp_path):
    from behavior.actions.final_eval import write_split_manifest

    m = tmp_path / "m.jsonl"
    m.write_text("".join(json.dumps({"sample_id": i, "split": s}) + "\n"
                         for i, s in enumerate(["train", "test", "val", "test"])))  # fmt: skip
    assert write_split_manifest(m, "test", tmp_path / "t" / "manifest_test.jsonl") == 2
    rows = (tmp_path / "t" / "manifest_test.jsonl").read_text().splitlines()
    assert [json.loads(r)["sample_id"] for r in rows] == [1, 3]


def test_final_eval_rechecks_val_scores_test_and_fuses_p2_format(tmp_path):
    from behavior.actions import final_eval as fe

    cfg = _study(tmp_path)
    root = tmp_path / "data"
    res = fe.run_final(cfg, root, tmp_path / "out")
    for run in ("W32-s0", "W32-s1"):
        r = res["seeds"][run]
        assert r["val_recheck_max_abs_diff"] <= 1e-5  # the study's own val_probs reproduced
        t = r["test"]
        assert t["n"] == 8 and t["macro_f1"] == 1.0 and t["macro_f1_ci_clip_bootstrap"][0] == 1.0
        assert t["without_deliberate_clips"] == {
            "excluded_clips": ["v36.avi"], "n": 7, "macro_f1": 1.0}  # fmt: skip
        assert t["by_person_height"] and t["by_site"]
        assert (tmp_path / "out" / run / "test_probs.npz").exists()
    assert res["summary"]["test_macro_f1"]["n_seeds"] == 2
    assert json.loads((tmp_path / "out" / "final.json").read_text())["summary"]

    # P2's mvit_train.py writes sample_id / label (singular) and no window_ends: fusion reads it
    p2 = root / "p2"
    p2.mkdir()
    for split in ("val", "test"):
        z = np.load(tmp_path / "out" / "W32-s0" / f"{split}_probs.npz")
        np.savez(p2 / f"{split}_probs.npz", sample_id=z["sample_ids"], label=z["labels"],
                 probs=np.full_like(z["probs"], 0.5), classes=z["classes"])  # fmt: skip
    cfg["p2_runs"] = {"mvitv2_s": "p2", "qwen3_vl": "not-delivered"}
    assert list(fe.delivered(cfg, root)) == ["mvitv2_s"]
    v = fe.check_p2_val(cfg, root)["mvitv2_s"]["W32-s0"]  # val only, against the study's files
    assert v["n_matched"] == 8 and v["keypoint_macro_f1"] == 1.0 and v["dropped"]["only_b"] == 0
    fus = fe.run_fusion(cfg, root, tmp_path / "out")  # from the saved probabilities, no re-scoring
    f = fus["mvitv2_s"]["seeds"]["W32-s0"]
    assert f["n_test_matched"] == 8 and f["dropped"]["test"] == {"only_a": 0, "only_b": 0}
    assert f["a"]["macro_f1"] == 1.0 and f["fused"]["macro_f1"] == 1.0
    assert fus["mvitv2_s"]["summary"]["fused_macro_f1"]["n_seeds"] == 2
    assert v["weight_keypoint"] == 0.5  # the weight frozen in the config
    cfg["frozen_fusion_weights"]["mvitv2_s"]["W32-s1"] = 0.7  # val no longer chooses the frozen one
    with pytest.raises(ValueError, match="changed after freezing"):
        fe.run_fusion(cfg, root, tmp_path / "out")
    cfg["frozen_fusion_weights"]["mvitv2_s"]["W32-s1"] = 0.5
    assert json.loads((tmp_path / "out" / "fusion.json").read_text())["mvitv2_s"]
    cfg["decision"] = _decision(tmp_path / "p.md", "Proposed")
    with pytest.raises(PermissionError):
        fe.run_fusion(cfg, root, tmp_path / "out")
    assert fe.check_p2_val(cfg, root)  # the val check needs no decision


def test_val_recheck_refuses_a_checkpoint_that_does_not_reproduce_the_study(tmp_path):
    from behavior.actions import final_eval as fe

    cfg = _study(tmp_path, seeds=(0,))
    ref = tmp_path / "data" / "study" / "W32-s0" / "val_probs.npz"
    z = dict(np.load(ref))
    z["probs"] = z["probs"][:, ::-1].copy()  # as if best.pt were not the selected epoch
    np.savez(ref, **z)
    with pytest.raises(ValueError, match="re-scored val differs"):
        fe.run_final(cfg, tmp_path / "data", tmp_path / "out")
