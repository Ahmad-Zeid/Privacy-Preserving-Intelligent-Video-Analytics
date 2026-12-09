"""Scoring an active-learning model on golden A: the right settings reach compare()."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from perception.active_learning.archive import DriveError
from perception.active_learning.score_golden import local_golden, score_golden
from perception.labeling.sam3_labels import REPO

CONFIG = REPO / "configs/active_learning/al_v1.yaml"
GOLDEN_FRAMES = ["clipA__00000.jpg", "clipB__00150.jpg"]  # conftest's toy golden A
ANNOTATIONS = "_annotations.coco.json"
GOLDEN = yaml.safe_load((REPO / "configs/detector/golden_A_scoring.yaml").read_text())


@pytest.fixture(autouse=True)
def drive_golden(tmp_path, make_golden_a):
    """The tests use tmp_path or tmp_path/data as DATA_ROOT: both get a toy golden A."""
    make_golden_a(tmp_path)
    make_golden_a(tmp_path / "data")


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
    score_golden(
        CONFIG, tmp_path / "data", tmp_path / "x0", run_compare=fake, local=tmp_path / "local"
    )
    call = fake.calls[0]
    assert call["size"] == "medium"
    assert call["checkpoint"] is None  # plain COCO RF-DETR
    assert Path(call["dataset_dir"]) == tmp_path / "local" / GOLDEN["dataset"]  # local copy
    assert call["split"] == "test"
    assert call["rename"] == {"briefcase": "handbag", "shopping bag": "handbag"}
    assert Path(call["out"]) == tmp_path / "x0/scores.json"


def test_run_record_has_commit_config_seed_and_scores(tmp_path):
    score_golden(
        CONFIG,
        tmp_path / "data",
        tmp_path / "x0",
        run_compare=FakeCompare(),
        local=tmp_path / "local",
    )
    run = json.loads((tmp_path / "x0/run.json").read_text())
    assert run["git_commit"]
    assert run["config"]["name"] == "al-v1" and run["seed"] == 0
    assert run["golden"] == GOLDEN
    assert run["checkpoint"] is None and run["frames_labeled"] == 0
    assert run["scores"]["ready_made"]["clean"]["all"]["AP"] == 0.3


def test_a_relative_checkpoint_is_under_data_root(tmp_path):
    fake = FakeCompare()
    ckpt = "runs/a/last.pth"
    score_golden(
        CONFIG,
        tmp_path,
        tmp_path / "r1",
        ckpt,
        frames_labeled=20,
        run_compare=fake,
        local=tmp_path / "local",
    )
    assert Path(fake.calls[0]["checkpoint"]) == tmp_path / "runs/a/last.pth"
    assert json.loads((tmp_path / "r1/run.json").read_text())["frames_labeled"] == 20


def test_scores_never_go_inside_the_repo(tmp_path):
    with pytest.raises(ValueError, match="inside the repo"):
        score_golden(
            CONFIG,
            tmp_path,
            REPO / "perception",
            run_compare=FakeCompare(),
            local=tmp_path / "local",
        )


def test_extra_fields_are_recorded_and_the_training_seed_wins(tmp_path):
    extra = {"strategy": "random", "round": 2, "seed": 1, "selector": False}
    score_golden(
        CONFIG,
        tmp_path / "data",
        tmp_path / "r",
        run_compare=FakeCompare(),
        extra=extra,
        local=tmp_path / "local",
    )
    run = json.loads((tmp_path / "r/run.json").read_text())
    assert run["strategy"] == "random" and run["round"] == 2 and run["selector"] is False
    assert run["seed"] == 1  # the training seed, not the selection seed


def test_sam3_config_hash_is_recorded_when_the_labels_are_there(tmp_path):
    score_golden(
        CONFIG,
        tmp_path / "data",
        tmp_path / "a",
        run_compare=FakeCompare(),
        local=tmp_path / "local",
    )
    assert json.loads((tmp_path / "a/run.json").read_text())["sam3_config_sha256"] is None
    labels = tmp_path / "data" / yaml.safe_load(CONFIG.read_text())["pseudo_labels"]
    labels.mkdir(parents=True)
    (labels / "config.json").write_text("{}")
    score_golden(
        CONFIG,
        tmp_path / "data",
        tmp_path / "b",
        run_compare=FakeCompare(),
        local=tmp_path / "local",
    )
    sha = json.loads((tmp_path / "b/run.json").read_text())["sam3_config_sha256"]
    assert sha == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"  # sha256("{}")


# --- golden A: Drive -> local disk once per session ----------------------------------------


def test_compare_reads_only_the_local_copy_of_golden_a(tmp_path):
    fake = FakeCompare()
    score_golden(CONFIG, tmp_path / "data", tmp_path / "r", run_compare=fake, local=tmp_path / "l")
    local = tmp_path / "l" / GOLDEN["dataset"] / "test"
    assert Path(fake.calls[0]["dataset_dir"]) == tmp_path / "l" / GOLDEN["dataset"]
    assert sorted(p.name for p in local.iterdir()) == sorted([*GOLDEN_FRAMES, ANNOTATIONS])
    drive = tmp_path / "data" / GOLDEN["dataset"] / "test"
    assert (local / ANNOTATIONS).read_bytes() == (drive / ANNOTATIONS).read_bytes()
    run = json.loads((tmp_path / "r/run.json").read_text())
    assert run["golden_source"] == str(tmp_path / "data" / GOLDEN["dataset"])


class Copier:
    """shutil.copyfile that fails like a dropped Drive mount `fail[name]` times, then works."""

    def __init__(self, fail=None):
        self.fail, self.copied = dict(fail or {}), []

    def __call__(self, src, dst):
        name = Path(src).name
        if self.fail.get(name, 0):
            self.fail[name] -= 1
            raise ConnectionAbortedError(103, "Software caused connection abort", str(src))
        self.copied.append(name)
        shutil.copyfile(src, dst)


def test_golden_pictures_already_copied_are_skipped(tmp_path):
    local_golden(GOLDEN, tmp_path / "data", tmp_path / "l", copy=Copier(), sleep=lambda s: None)
    again = Copier()
    local_golden(GOLDEN, tmp_path / "data", tmp_path / "l", copy=again, sleep=lambda s: None)
    assert again.copied == [ANNOTATIONS]  # the answer key is always copied again: it is tiny


def test_golden_copy_retries_when_drive_drops(tmp_path):
    waits = []
    copier = Copier(fail={GOLDEN_FRAMES[1]: 2})
    got = local_golden(GOLDEN, tmp_path / "data", tmp_path / "l", copy=copier, sleep=waits.append)
    assert (got / "test" / GOLDEN_FRAMES[1]).exists() and waits == [10, 20]
    assert not list((got / "test").glob("*.part"))


def test_golden_copy_stops_with_remount_instructions(tmp_path):
    copier = Copier(fail={GOLDEN_FRAMES[0]: 99})
    with pytest.raises(DriveError, match="remount"):
        local_golden(GOLDEN, tmp_path / "data", tmp_path / "l", copy=copier, sleep=lambda s: None)


def test_missing_golden_a_says_where_it_was_looked_for(tmp_path):
    with pytest.raises(FileNotFoundError, match="golden A"):
        local_golden(GOLDEN, tmp_path / "nothing", tmp_path / "l", sleep=lambda s: None)
