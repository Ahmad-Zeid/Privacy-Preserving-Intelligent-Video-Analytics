"""Recipe trial: random pool frames, raw SAM 3 labels, frozen and unfrozen (fake trainer)."""

import csv
import hashlib
import json
from types import SimpleNamespace

import pytest
import yaml

from perception.active_learning.checks import StartCheckError
from perception.active_learning.trial import levels_off, read_curve, run_config, trial
from perception.labeling.sam3_labels import REPO

RECIPE = yaml.safe_load((REPO / "configs/active_learning/recipe_v1.yaml").read_text())
LIGHTNING_CSV = """epoch,step,train/loss,val/mAP_50,val/mAP_50_95
0,4,1.0,,
0,4,,0.30,0.10
1,9,0.9,,
1,9,,0.40,0.20
2,14,,0.41,0.21
"""


def test_run_config_sets_name_dataset_and_freezing_only():
    cfg = run_config(RECIPE, "t-frozen", "al/al-v1/trial", freeze=True)
    assert cfg["name"] == "t-frozen" and cfg["dataset"] == "al/al-v1/trial"
    assert cfg["model_options"] == {"freeze_encoder": True}
    assert cfg["train"] == RECIPE["train"] and cfg["labels"] == RECIPE["labels"]
    assert RECIPE["model_options"] == {}  # the recipe itself is not changed


def test_recipe_is_the_agreed_one():
    t = RECIPE["train"]
    assert (t["lr"], t["lr_encoder"], t["images_per_update"]) == (1e-4, 1.5e-4, 8)
    assert t["early_stopping"] is False and t["epochs"] == 40
    assert RECIPE["labels"] == {"damaged_train": 0.4, "damaged_valid": 0.4, "valid_images": 300}
    assert RECIPE["coco_start"] == {}


def test_read_curve_takes_the_validation_rows_one_based(tmp_path):
    (tmp_path / "metrics.csv").write_text(LIGHTNING_CSV)
    curve = read_curve(tmp_path / "metrics.csv")
    assert [p["epoch"] for p in curve] == [1, 2, 3]
    assert [p["mAP_50_95"] for p in curve] == [0.10, 0.20, 0.21]
    assert curve[0]["mAP_50"] == 0.30


def test_read_curve_names_the_columns_when_map_is_missing(tmp_path):
    (tmp_path / "metrics.csv").write_text("epoch,step,train/loss\n0,1,1.0\n")
    with pytest.raises(ValueError, match="train/loss"):
        read_curve(tmp_path / "metrics.csv")


def test_levels_off_is_the_first_epoch_within_5_percent_of_the_best():
    curve = [{"epoch": e, "mAP_50_95": m} for e, m in enumerate([0.1, 0.2, 0.29, 0.3, 0.3], 1)]
    assert levels_off(curve) == 3  # 0.29 >= 0.95 * 0.30
    assert levels_off([]) is None


def fake_train(config, data_root, seed, out_dir):
    """Writes what RF-DETR would: metrics.csv and the final checkpoint."""
    cfg = yaml.safe_load(open(config))
    dataset = data_root / cfg["dataset"]
    assert (dataset / "train/_annotations.coco.json").exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.csv").write_text(LIGHTNING_CSV)
    (out_dir / "last_ema.pth").write_bytes(b"weights")
    fake_train.calls.append(cfg)


@pytest.fixture
def setup(tmp_path, make_sam3_archive):
    """SAM 3 archives on 'Drive' (3 train clips, 1 valid, 1 test) and a 2-frame trial config."""
    drive = tmp_path / "drive/data"
    backup = drive / "labels/sam3_v"
    for split, clips in (("train", ["clipA", "clipB", "clipC"]), ("valid", ["clipV"])):
        for clip in clips:
            make_sam3_archive(backup, split, clip, n_frames=3)
    make_sam3_archive(backup, "test", "clipT", n_frames=3)  # on Drive, never copied or read
    (tmp_path / "train.txt").write_text("clipA\nclipB\nclipC\n")
    (tmp_path / "valid.txt").write_text("clipV\n")
    cfg = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
    cfg |= {"pseudo_labels": "labels/sam3_v", "train_clips": str(tmp_path / "train.txt")}
    cfg |= {"valid_clips": str(tmp_path / "valid.txt"), "trial": cfg["trial"] | {"frames": 2}}
    config = tmp_path / "al.yaml"
    config.write_text(yaml.safe_dump(cfg))
    fake_train.calls = []
    return SimpleNamespace(
        config=config,
        cfg=cfg,
        drive=drive,
        backup=backup,
        local=tmp_path / "local",
        out=tmp_path / "runs/trial",
    )


def scorer(start, coco):
    """Stands in for checks.score_start: the APs of the starting model and of plain COCO."""

    def score(dataset_dir, recipe, classes, merge, work):
        score.calls.append(dataset_dir)
        assert (dataset_dir / "valid/_annotations.coco.json").exists()
        return {"start": start, "coco": coco}

    score.calls = []
    return score


def run_trial(s, start=0.28, coco=0.29):
    score = scorer(start, coco)
    return trial(s.config, s.local, s.drive, s.out, train_fn=fake_train, start_scorer=score)


def test_trial_trains_both_settings_on_the_same_frames_and_saves_curves(setup):
    cfg, backup, local = setup.cfg, setup.backup, setup.local
    run = run_trial(setup)

    assert [c["model_options"] for c in fake_train.calls] == [
        {"freeze_encoder": False},
        {"freeze_encoder": True},
    ]
    assert len({c["dataset"] for c in fake_train.calls}) == 1  # same frames for both
    train = json.loads(
        (local / fake_train.calls[0]["dataset"] / "train/_annotations.coco.json").read_text()
    )
    assert len(train["images"]) == 2
    assert len({i["file_name"].split("/")[0] for i in train["images"]}) == 2  # 1 per clip
    assert [c["name"] for c in train["categories"]] == cfg["classes"]  # briefcase -> handbag
    valid = json.loads(
        (local / fake_train.calls[0]["dataset"] / "valid/_annotations.coco.json").read_text()
    )
    assert len(valid["images"]) == 3  # all of SAM 3 valid here (fewer than 300)

    out = setup.out
    saved = json.loads((out / "run.json").read_text())
    assert saved["git_commit"] and saved["seed"] == cfg["seed"]
    assert (
        saved["sam3_config_sha256"]
        == hashlib.sha256((backup / "config.json").read_bytes()).hexdigest()
    )
    assert saved["frames"] == [i["file_name"] for i in train["images"]]
    assert set(saved["runs"]) == {"al-v1-trial-unfrozen", "al-v1-trial-frozen"}
    assert saved["runs"]["al-v1-trial-frozen"]["levels_off_epoch"] == 2
    assert saved["runs"]["al-v1-trial-frozen"]["final_checkpoint"].endswith("last_ema.pth")
    with open(out / "curves.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 6  # 3 epochs x 2 runs
    with open(out / "picks.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert run == saved
    archives = local / "archives/labels/sam3_v"  # everything was read from this local copy
    names = sorted(p.name for p in archives.iterdir())
    assert names == ["clipA.tar", "clipB.tar", "clipC.tar", "clipV.tar", "config.json"]


def test_plot_saves_a_picture(tmp_path):
    pytest.importorskip("matplotlib")
    from perception.active_learning.trial import plot_curves

    curve = [{"epoch": 1, "mAP_50_95": 0.1}, {"epoch": 2, "mAP_50_95": 0.2}]
    plot_curves({"unfrozen": curve, "frozen": curve}, tmp_path / "curves.png")
    assert (tmp_path / "curves.png").stat().st_size > 0


# --- epoch 0, leftovers, GPU ------------------------------------------------------------------


def test_the_starting_model_is_checked_before_any_training(setup):
    run = run_trial(setup, start=0.28, coco=0.29)
    check = json.loads((setup.out / "start_check.json").read_text())
    assert check["passed"] is True and check["start_AP"] == 0.28 and check["coco_AP"] == 0.29
    assert check["share"] == setup.cfg["trial"]["start_check"] == 0.8
    assert run["start_check"] == check


def test_a_starting_model_far_below_coco_stops_the_trial_before_training(setup):
    with pytest.raises(StartCheckError, match="0.012"):
        run_trial(setup, start=0.012, coco=0.29)
    assert fake_train.calls == []
    assert json.loads((setup.out / "start_check.json").read_text())["passed"] is False


def test_a_passed_check_is_not_redone_when_the_trial_continues(setup):
    run_trial(setup)
    again = scorer(0.28, 0.29)
    s = setup
    trial(s.config, s.local, s.drive, s.out, train_fn=fake_train, start_scorer=again)
    assert again.calls == []


def test_leftovers_of_a_run_made_before_the_check_are_refused(setup):
    old = setup.out / "al-v1-trial-unfrozen"
    old.mkdir(parents=True)
    (old / "last.ckpt").write_bytes(b"cpu run, wrong coco_start")
    with pytest.raises(ValueError, match="Delete the folder"):
        run_trial(setup)
    assert fake_train.calls == []


def test_the_real_trial_needs_a_gpu_before_anything_else(setup, monkeypatch):
    import perception.active_learning.trial as trial_module

    def no_gpu():
        raise RuntimeError("no GPU")

    monkeypatch.setattr(trial_module, "require_gpu", no_gpu)
    with pytest.raises(RuntimeError, match="no GPU"):
        trial(setup.config, setup.local, setup.drive, setup.out)  # real training: train_fn None
    assert not setup.local.exists()  # nothing was copied or unpacked
