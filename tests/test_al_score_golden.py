"""Scoring an active-learning model on golden A: the right settings reach compare()."""

import json
from pathlib import Path

import pytest
import yaml

from perception.active_learning.score_golden import score_golden
from perception.labeling.sam3_labels import REPO

CONFIG = REPO / "configs/active_learning/al_v1.yaml"
GOLDEN = yaml.safe_load((REPO / "configs/detector/golden_A_scoring.yaml").read_text())


class FakeCompare:
    def __init__(self):
        self.calls = []

    def __call__(self, size, dataset_dir, out, checkpoint=None, split="valid", rename=None):
        self.calls.append(dict(size=size, dataset_dir=dataset_dir, out=out, checkpoint=checkpoint))
        self.calls[-1] |= {"split": split, "rename": rename}
        result = {"ready_made": {"clean": {"all": {"AP": 0.3}}}, "labels_sha256": "abc"}
        Path(out).write_text(json.dumps(result))
        return result


def test_plain_coco_is_scored_on_golden_a_with_handbag_merges(tmp_path):
    fake = FakeCompare()
    score_golden(CONFIG, tmp_path / "data", tmp_path / "x0", run_compare=fake)
    call = fake.calls[0]
    assert call["size"] == "medium"
    assert call["checkpoint"] is None  # plain COCO RF-DETR
    assert Path(call["dataset_dir"]) == tmp_path / "data" / GOLDEN["dataset"]
    assert call["split"] == "test"
    assert call["rename"] == {"briefcase": "handbag", "shopping bag": "handbag"}
    assert Path(call["out"]) == tmp_path / "x0/scores.json"


def test_run_record_has_commit_config_seed_and_scores(tmp_path):
    score_golden(CONFIG, tmp_path / "data", tmp_path / "x0", run_compare=FakeCompare())
    run = json.loads((tmp_path / "x0/run.json").read_text())
    assert run["git_commit"]
    assert run["config"]["name"] == "al-v1" and run["seed"] == 0
    assert run["golden"] == GOLDEN
    assert run["checkpoint"] is None and run["frames_labeled"] == 0
    assert run["scores"]["ready_made"]["clean"]["all"]["AP"] == 0.3


def test_a_relative_checkpoint_is_under_data_root(tmp_path):
    fake = FakeCompare()
    ckpt = "runs/a/last.pth"
    score_golden(CONFIG, tmp_path, tmp_path / "r1", ckpt, frames_labeled=20, run_compare=fake)
    assert Path(fake.calls[0]["checkpoint"]) == tmp_path / "runs/a/last.pth"
    assert json.loads((tmp_path / "r1/run.json").read_text())["frames_labeled"] == 20


def test_scores_never_go_inside_the_repo(tmp_path):
    with pytest.raises(ValueError, match="inside the repo"):
        score_golden(CONFIG, tmp_path, REPO / "perception", run_compare=FakeCompare())


def test_extra_fields_are_recorded_and_the_training_seed_wins(tmp_path):
    extra = {"strategy": "random", "round": 2, "seed": 1, "selector": False}
    score_golden(CONFIG, tmp_path / "data", tmp_path / "r", run_compare=FakeCompare(), extra=extra)
    run = json.loads((tmp_path / "r/run.json").read_text())
    assert run["strategy"] == "random" and run["round"] == 2 and run["selector"] is False
    assert run["seed"] == 1  # the training seed, not the selection seed


def test_sam3_config_hash_is_recorded_when_the_labels_are_there(tmp_path):
    score_golden(CONFIG, tmp_path / "data", tmp_path / "a", run_compare=FakeCompare())
    assert json.loads((tmp_path / "a/run.json").read_text())["sam3_config_sha256"] is None
    labels = tmp_path / "data" / yaml.safe_load(CONFIG.read_text())["pseudo_labels"]
    labels.mkdir(parents=True)
    (labels / "config.json").write_text("{}")
    score_golden(CONFIG, tmp_path / "data", tmp_path / "b", run_compare=FakeCompare())
    sha = json.loads((tmp_path / "b/run.json").read_text())["sam3_config_sha256"]
    assert sha == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"  # sha256("{}")
