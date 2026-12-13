"""Detector training wrapper, with a fake RF-DETR (no torch, no downloads)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import perception.detector.train as train_module
from perception.detector.train import best_scores, leaderboard, train

SAM3_CLASSES = ["person", "backpack", "handbag", "suitcase", "briefcase", "shopping bag", "box"]
SAM3_CLASSES += ["laptop", "cell phone", "bottle", "umbrella", "book", "stroller"]
KEPT = ["person", "backpack", "handbag", "suitcase", "bottle", "cell phone"]
CONFIG = Path(__file__).resolve().parents[1] / "configs/detector/rfdetr_s_pseudolabel.yaml"


@pytest.fixture
def data_root(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5]}],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(SAM3_CLASSES)],
    }
    for split in ("train", "valid"):
        d = tmp_path / "data/labels/sam3_pseudo_v4" / split
        d.mkdir(parents=True)
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
    return tmp_path / "data"


@pytest.fixture
def calls(monkeypatch):
    """Replace rfdetr with a fake that records train() calls and writes the files RF-DETR writes."""
    seen = []

    class FakeModel:
        def __init__(self, **options):
            self.model_config = SimpleNamespace(pretrain_weights="coco.pth")
            FakeModel.options = options

        def train(self, **kw):
            seen.append(kw)
            out = Path(kw["output_dir"])
            (out / "last.ckpt").touch()
            (out / "metrics.csv").write_text("epoch,val/mAP_50_95\n0,0.3\n1,0.5\n2,0.4\n")

    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSmall=FakeModel))
    monkeypatch.setattr(train_module, "coco_start_weights", lambda *a: a[-1])
    return seen


def test_run_is_recorded_and_resumes(data_root, calls):
    run = train(CONFIG, data_root, seed=3)
    out = data_root.parent / "runs/rfdetr-s-pseudolabel-v2-s3"
    assert json.loads((out / "run.json").read_text()) == run
    assert run["seed"] == 3 and run["git_commit"]
    assert run["dataset"]["train"]["classes"] == KEPT  # only the config's classes
    assert run["best_val"] == {"val/mAP_50_95": 0.5}
    assert calls[0]["resume"] is None and calls[0]["seed"] == 3

    train(CONFIG, data_root, seed=3)
    assert len(calls) == 1  # finished: not repeated

    del run["best_val"]  # as after a disconnect
    (out / "run.json").write_text(json.dumps(run))
    train(CONFIG, data_root, seed=3)
    assert calls[1]["resume"] == str(out / "last.ckpt")


def test_leaderboard_sorts_finished_runs(tmp_path):
    for name, score in {"a": 0.2, "b": 0.6, "unfinished": None}.items():
        (tmp_path / name).mkdir()
        run = {"best_val": {"val/mAP_50": 0.9, "val/mAP_50_95": score}} if score else {}
        (tmp_path / name / "run.json").write_text(json.dumps(run))
    assert leaderboard(tmp_path) == [(0.6, "b"), (0.2, "a")]


def test_changed_labels_do_not_continue_an_old_run(data_root, calls):
    train(CONFIG, data_root)
    ann = data_root / "labels/sam3_pseudo_v4/train/_annotations.coco.json"
    ann.write_text(ann.read_text().replace("[0, 0, 5, 5]", "[1, 1, 5, 5]"))
    with pytest.raises(ValueError, match="other settings or data"):
        train(CONFIG, data_root)
    assert len(calls) == 1


def test_missing_split_is_reported(data_root, calls):
    (data_root / "labels/sam3_pseudo_v4/valid/_annotations.coco.json").unlink()
    with pytest.raises(FileNotFoundError, match="valid"):
        train(CONFIG, data_root)


def test_best_scores_skips_empty_cells(tmp_path):
    f = tmp_path / "metrics.csv"
    f.write_text(
        "epoch,train/loss,val/mAP_50_95,val/ema_mAP_50_95\n0,9,,\n0,,0.2,0.1\n1,,0.1,0.3\n"
    )
    assert best_scores(f) == {"val/mAP_50_95": 0.2, "val/ema_mAP_50_95": 0.3}


def test_classes_start_from_their_coco_rows(data_root, calls):
    """The configs turn coco_start on; RF-DETR gets the rewritten weights as pretrain_weights."""
    import yaml

    from perception.detector.coco_start import coco_rows

    assert yaml.safe_load(CONFIG.read_text())["coco_start"] == {}  # all kept classes are COCO's
    train(CONFIG, data_root)
    out = data_root.parent / "runs/rfdetr-s-pseudolabel-v2-s0"
    assert sys.modules["rfdetr"].RFDETRSmall.options["pretrain_weights"] == str(
        out / "coco_start.pth"
    )

    coco = {1: "person", 2: "bicycle", 27: "backpack", 33: "suitcase"}
    ours = [{"id": 1, "name": "person"}, {"id": 2, "name": "backpack"}]
    ours.append({"id": 3, "name": "briefcase"})
    # RF-DETR trains category id k on class-layer row k - 1; the last row is the spare one
    assert coco_rows(ours, {"briefcase": "suitcase"}, coco) == [1, 27, 33, 0]
    with pytest.raises(ValueError, match="not a COCO class"):
        coco_rows(ours, {}, coco)
    with pytest.raises(ValueError, match="ids must be"):
        coco_rows([{"id": 2, "name": "person"}], {}, coco)


def test_batch_fits_the_gpu_and_keeps_pictures_per_update():
    from perception.detector.train import fit_batch

    cfg = {"model": "medium", "train": {"batch_size": "auto", "images_per_update": 16}}
    sizes = {gb: fit_batch(cfg, gb) for gb in (14.6, 44.4, 79.2, None)}
    assert [(t["batch_size"], t["grad_accum_steps"]) for t in sizes.values()] == [
        (4, 4),  # T4
        (8, 2),  # L40S
        (16, 1),  # A100 80 GB
        (4, 4),  # no GPU visible
    ]
    big = {"model": "large", "train": cfg["train"] | {"resolution": 832}}
    assert fit_batch(big, 44.4)["batch_size"] == 2
    fixed = {"model": "medium", "train": {"batch_size": 4, "grad_accum_steps": 4}}
    assert fit_batch(fixed, 79.2) == fixed["train"]


def test_only_classes_drops_and_renumbers():
    from perception.detector.train import only_classes

    coco = {"categories": [{"id": 1, "name": "box"}, {"id": 2, "name": "person"}]}
    coco["annotations"] = [{"id": 1, "category_id": 1}, {"id": 2, "category_id": 2}]
    out = only_classes(coco, ["person"])
    assert out["categories"] == [{"id": 1, "name": "person", "supercategory": ""}]
    assert out["annotations"] == [{"id": 2, "category_id": 1}]
    with pytest.raises(ValueError, match="not in the labels"):
        only_classes(coco, ["laptop"])


def test_aliases_merge_before_filtering_without_mutating_source():
    from perception.detector.train import only_classes

    coco = {
        "categories": [{"id": 1, "name": "briefcase"}, {"id": 2, "name": "handbag"}],
        "annotations": [{"id": 1, "category_id": 1}, {"id": 2, "category_id": 2}],
    }
    result = only_classes(coco, ["handbag"], {"briefcase": "handbag"})
    assert [a["category_id"] for a in result["annotations"]] == [1, 1]
    assert coco["annotations"][1]["category_id"] == 2
    assert coco["categories"][0]["name"] == "briefcase"
