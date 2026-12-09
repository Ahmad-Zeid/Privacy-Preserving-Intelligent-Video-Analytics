"""Fairness, selection, and recovery of the four-run LR search; CPU only, no downloads."""

import copy
import json
from pathlib import Path

import pytest
import yaml

import perception.detector.targeted_search as module

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "configs/detector/pipeline_lr_search.yaml"


def test_four_pairs_share_the_same_screen_and_baseline_is_resume_compatible():
    search = yaml.safe_load(SETTINGS.read_text())
    base = yaml.safe_load((ROOT / search["base"]).read_text())
    before = copy.deepcopy(base)
    pairs = set()
    for choice in search["candidates"]:
        cfg = module.candidate_config(base, choice, search, "screen")
        pairs.add((cfg["train"]["lr"], cfg["train"]["lr_encoder"]))
        assert cfg["train"]["epochs"] == 5 and not cfg["train"]["early_stopping"]
        assert cfg["labels"]["train_images"] == 6000
        assert "valid_images" not in cfg["labels"]
        assert cfg["train"]["resolution"] == 704
        assert cfg["labels"]["classes"] == base["labels"]["classes"]
    assert len(pairs) == 4 and base == before
    assert module.candidate_config(base, search["candidates"][0], search, "final") == base


def test_search_promotes_by_validation_only_and_preserves_baseline_checkpoint(
    tmp_path, monkeypatch
):
    settings = yaml.safe_load(SETTINGS.read_text())
    base = yaml.safe_load((ROOT / settings["base"]).read_text())
    baseline = tmp_path / "runs" / f"{base['name']}-s0"
    baseline.mkdir(parents=True)
    (baseline / "last.ckpt").write_text("preserved baseline checkpoint")
    original = {"config": base, "git_commit": "original", "seed": 0}
    (baseline / "run.json").write_text(json.dumps(original))
    monkeypatch.setattr(module, "audit", lambda *args, **kwargs: {"splits": {"train": "hash"}})
    calls = []

    def run(cfg, data, out, seed):
        calls.append((cfg, out))
        out.mkdir(parents=True, exist_ok=True)
        value = 0.6 if cfg["train"]["lr_encoder"] == 0.00015 else 0.3
        (out / "metrics.csv").write_text(f"epoch,val/mAP_50_95,val/AP/backpack\n0,{value},0.2\n")
        return value

    winner = module.search(SETTINGS, tmp_path / "data", tmp_path, runner=run)
    assert len(calls) == 6
    assert [cfg["train"]["epochs"] for cfg, _ in calls[:4]] == [5] * 4
    assert [cfg["train"]["epochs"] for cfg, _ in calls[4:]] == [40] * 2
    assert calls[4][1] == baseline
    assert (baseline / "last.ckpt").read_text() == "preserved baseline checkpoint"
    root = tmp_path / "runs/pipeline-lr-search-v1"
    assert json.loads((root / "baseline-before-search.json").read_text()) == original
    assert winner["per_class"] == {"val/AP/backpack": 0.2}
    changed = dict(settings, seed=123)
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="incomparable"):
        module.search(path, tmp_path / "data", tmp_path, runner=run)


def test_interrupted_run_is_not_treated_as_finished(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"best_val": {"val/mAP_50_95": 0.4}, "config": {}}))
    module.mark_interrupted(tmp_path)
    value = json.loads(path.read_text())
    assert "best_val" not in value
    assert value["interrupted_best_val"] == {"val/mAP_50_95": 0.4}
    assert value["interrupted_for_search"]


def test_score_requires_primary_map_and_checkpoint(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"best_val": {"val/mAP_50": 0.9}}))
    with pytest.raises(KeyError):
        module.completed_score(tmp_path)
    path.write_text(json.dumps({"best_val": {"val/mAP_50_95": 0.4}}))
    with pytest.raises(ValueError):
        module.completed_score(tmp_path)
    (tmp_path / "checkpoint_best_total.pth").touch()
    assert module.completed_score(tmp_path) == 0.4


def test_completed_trial_is_skipped_and_mismatched_config_rejected(tmp_path, monkeypatch):
    cfg = {"name": "trial", "train": {}}
    (tmp_path / "run.json").write_text(
        json.dumps({"config": cfg, "seed": 0, "best_val": {"val/mAP_50_95": 0.5}})
    )
    (tmp_path / "checkpoint_best_total.pth").touch()
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("must skip")
    )
    assert module.run_candidate(cfg, tmp_path, tmp_path, 0) == 0.5
    with pytest.raises(ValueError, match="differs"):
        module.run_candidate(dict(cfg, name="different"), tmp_path, tmp_path, 0)


def test_restore_refuses_missing_labels_instead_of_relabeling(tmp_path, monkeypatch):
    search = yaml.safe_load(SETTINGS.read_text())
    base = yaml.safe_load((ROOT / search["base"]).read_text())
    monkeypatch.setattr(
        module, "label", lambda **kwargs: pytest.fail("must not label missing videos")
    )
    with pytest.raises(FileNotFoundError, match="no automatic relabeling"):
        module.restore_labels(base, tmp_path / "data", tmp_path / "drive")


def test_ranking_rejects_nonfinite_scores_and_has_stable_ties():
    assert module.rank([{"id": "b", "score": 0.5}, {"id": "a", "score": 0.5}], 1)[0]["id"] == "a"
    with pytest.raises(ValueError, match="nonfinite"):
        module.rank([{"id": "a", "score": float("nan")}], 1)
