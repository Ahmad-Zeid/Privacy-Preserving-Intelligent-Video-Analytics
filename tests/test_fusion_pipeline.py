"""Late fusion inside the pipeline: per-person score timelines, frozen weight only (CPU)."""

from pathlib import Path

import pytest
import yaml

from behavior.actions import fusion
from behavior.run import fused_actions

ROOT = Path(__file__).resolve().parents[1]
FINAL = yaml.safe_load((ROOT / "configs/actions/p1_final.yaml").read_text())


def p(a, b):
    return {"carry": a, "walk": b}


def test_scores_are_fused_by_person_and_nearest_time_and_abstain_otherwise():
    kp = {1: [(1.0, p(0.8, 0.2)), (2.0, p(0.6, 0.4))], 2: [(1.0, p(0.5, 0.5))]}
    rgb = {1: [(1.1, p(0.2, 0.8)), (5.0, p(0.0, 1.0))], 3: [(1.0, p(1.0, 0.0))]}
    out = fusion.fuse_action_scores(kp, rgb, 0.25, tol_s=0.5)
    assert out[1] == [(1.0, p(0.35, 0.65)), (2.0, p(0.6, 0.4)), (5.0, p(0.0, 1.0))]
    assert out[2] == [(1.0, p(0.5, 0.5))]  # RGB has nothing for person 2: keypoints decide
    assert out[3] == [(1.0, p(1.0, 0.0))]  # no skeleton for person 3: RGB decides
    assert fusion.fuse_action_scores(kp, rgb, 1.0, 0.5)[1][0] == (1.0, p(0.8, 0.2))


def test_fusion_refuses_other_classes_and_bad_weights():
    with pytest.raises(ValueError, match="class lists differ"):
        fusion.fuse_action_scores({1: [(1.0, p(1, 0))]}, {1: [(1.0, {"run": 1.0})]}, 0.5, 0.5)
    with pytest.raises(ValueError, match="not in"):
        fusion.fuse_action_scores({}, {}, 1.5, 0.5)


def test_score_files_round_trip_and_reject_non_probabilities(tmp_path):
    s = {4: [(2.0, p(0.3, 0.7)), (1.0, p(0.9, 0.1))]}
    fusion.write_action_scores(s, tmp_path / "rgb.jsonl")
    assert fusion.read_action_scores(tmp_path / "rgb.jsonl") == {4: sorted(s[4])}
    (tmp_path / "bad.jsonl").write_text('{"track_id": 1, "t": 0, "probs": {"a": 0.9, "b": 0.9}}\n')
    with pytest.raises(ValueError):
        fusion.read_action_scores(tmp_path / "bad.jsonl")


def test_pipeline_uses_only_a_frozen_weight(tmp_path):
    run = FINAL["selected"]["runs"][0]
    if FINAL.get("frozen_fusion_weights") is None:  # today: nothing frozen, so nothing is fused
        with pytest.raises(PermissionError, match="no frozen fusion weight"):
            fusion.pipeline_weight(FINAL, run)
    frozen = dict(FINAL, frozen_fusion_weights={FINAL["fuse_with"]: {run: 0.7}})
    assert fusion.pipeline_weight(frozen, run) == 0.7
    fusion.write_action_scores({1: [(1.0, p(0.0, 1.0))]}, tmp_path / "rgb.jsonl")
    with pytest.raises(ValueError, match="needs --actions-model"):
        fused_actions(None, tmp_path / "rgb.jsonl", None)
