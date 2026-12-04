"""Hyperparameter search logic, with fake trials (no torch, no downloads)."""

import json
from pathlib import Path

import yaml

from perception.detector.search import repeat, sample_trials, search, trial_config
from perception.detector.train import dataset_view

CONFIG = Path(__file__).resolve().parents[1] / "configs/detector/search.yaml"


def test_trials_are_different_and_start_with_the_base():
    space = yaml.safe_load(CONFIG.read_text())["space"]
    trials = sample_trials(space, 30, seed=0)
    assert trials[0] == {} and len({json.dumps(t) for t in trials}) == 30
    assert trials == sample_trials(space, 30, seed=0)


def test_trial_config_sets_nested_keys_without_touching_the_base():
    base = {"model": "medium", "train": {"lr": 1, "epochs": 20}}
    choice = {"model": "small", "train.lr": 2, "labels.min_score": 0.7}
    cfg = trial_config(base, choice, {"epochs": 3, "train_images": 10}, "t")
    assert cfg["model"] == "small" and cfg["train"] == {"lr": 2, "epochs": 3}
    assert cfg["labels"] == {"min_score": 0.7, "train_images": 10}
    assert base["train"] == {"lr": 1, "epochs": 20}


def test_best_trials_move_on_and_crashed_ones_do_not(tmp_path):
    ran = []

    def fake_run(cfg, data_root, out, seed, keep_weights, gpu=""):
        ran.append((out.name, keep_weights))
        i = int(out.name[-2:])
        return None if i == 29 else i / 100  # the highest trial crashes

    search(CONFIG, tmp_path, tmp_path / "out", run=fake_run)
    names = [n for n, _ in ran]
    assert len(names) == 30 + 8 + 2
    assert names[30:] == [f"stage2-trial{i}" for i in range(28, 20, -1)] + [
        "stage3-trial28",
        "stage3-trial27",
    ]
    assert [k for _, k in ran] == [False] * 38 + [True] * 2
    assert len(json.loads((tmp_path / "out/results.json").read_text())) == 40


def test_dataset_view_filters_training_labels_only(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / "d" / split / "clip").mkdir(parents=True)
        (tmp_path / "d" / split / "clip/0.jpg").write_text("picture")
        anns = [{"id": i, "image_id": 1, "score": s} for i, s in enumerate((0.5, 0.9))]
        images = [{"id": i, "file_name": f"clip/{i}.jpg"} for i in range(5)]
        coco = {"images": images, "annotations": anns, "categories": []}
        (tmp_path / "d" / split / "_annotations.coco.json").write_text(json.dumps(coco))
    view = dataset_view(tmp_path / "d", tmp_path / "v", {"min_score": 0.8, "valid_images": 2})

    def read(split):
        return json.loads((view / split / "_annotations.coco.json").read_text())

    assert [a["score"] for a in read("train")["annotations"]] == [0.9]
    assert len(read("train")["images"]) == 5 and len(read("valid")["images"]) == 2
    assert (view / "train/clip/0.jpg").read_text() == "picture"


def test_repeat_trains_the_same_settings_with_other_seeds(tmp_path):
    (tmp_path / "best").mkdir()
    run = {"config": {"name": "x"}, "best_val": {"val/mAP_50_95": 0.5}}
    (tmp_path / "best/run.json").write_text(json.dumps(run))
    seen = []

    def fake_run(cfg, data_root, out, seed, keep_weights, gpu=""):
        seen.append((cfg["name"], out.name, seed))
        return 0.6

    assert repeat(tmp_path / "best", tmp_path, run=fake_run) == [0.5, 0.6, 0.6]
    assert seen == [("x", "best-seed1", 1), ("x", "best-seed2", 2)]
