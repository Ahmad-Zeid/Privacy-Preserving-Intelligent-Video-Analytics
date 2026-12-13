"""Final-run guards: CPU-only synthetic annotations; no downloads or model weights."""

import ast
import copy
import json
from pathlib import Path

import pytest
import yaml

from perception.detector.final_run import audit, make_view, score

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/detector/rfdetr_m_pipeline_final.yaml"


@pytest.fixture
def dataset(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    settings = cfg["final_run"]
    for split in ("train", "valid"):
        settings[f"min_{split}_boxes"] = 1
        settings[f"min_{split}_videos"] = 1
    lists = {}
    for split in ("train", "valid", "test"):
        path = tmp_path / f"{split}.txt"
        path.write_text(f"{split}_video\n")
        lists[split] = str(path)
    labeling = tmp_path / "labeling.yaml"
    labeling.write_text(yaml.safe_dump({"clips": lists}))
    settings["labeling_config"] = str(labeling)
    cfg["labels"]["rename"] = {"briefcase": "handbag"}
    classes = ["person", "backpack", "briefcase", "suitcase"]
    for split in ("train", "valid", "test"):
        folder = tmp_path / "data" / split
        folder.mkdir(parents=True)
        images, anns = [], []
        for i, _name in enumerate(classes, 1):
            filename = f"{split}_video/{i}.jpg"
            image = folder / filename
            image.parent.mkdir(exist_ok=True)
            image.touch()
            images.append({"id": i, "file_name": filename, "width": 100, "height": 100})
            anns.append({"id": i, "image_id": i, "category_id": i, "bbox": [10, 10, 20, 30]})
        coco = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": i, "name": n} for i, n in enumerate(classes, 1)],
        }
        (folder / "_annotations.coco.json").write_text(json.dumps(coco))
    return tmp_path / "data", cfg


def test_audit_counts_distinct_videos_and_target_classes(dataset):
    data, cfg = dataset
    report = audit(data, cfg, check_images=False)
    handbag = report["splits"]["train"]["classes"]["handbag"]
    assert handbag["boxes"] == handbag["videos"] == 1
    assert handbag["median_short_side_at_model_px"] == 140.8
    assert "test" not in report["splits"]


def test_audit_refuses_partial_dataset_and_missing_images(dataset):
    data, cfg = dataset
    path = Path(
        yaml.safe_load(Path(cfg["final_run"]["labeling_config"]).read_text())["clips"]["train"]
    )
    path.write_text("train_video\nmissing_video\n")
    with pytest.raises(ValueError, match="expected all"):
        audit(data, cfg, check_images=False)
    path.write_text("train_video\n")
    (data / "train/train_video/1.jpg").unlink()
    with pytest.raises(ValueError, match="missing or unsafe"):
        audit(data, cfg, check_images=False)


def test_audit_refuses_invalid_boxes_and_weak_coverage(dataset):
    data, cfg = dataset
    weak = copy.deepcopy(cfg)
    weak["final_run"]["min_train_videos"] = 2
    with pytest.raises(ValueError, match="too few videos"):
        audit(data, weak, check_images=False)
    ann = data / "train/_annotations.coco.json"
    coco = json.loads(ann.read_text())
    coco["annotations"][0]["bbox"][2] = -2
    ann.write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="invalid box"):
        audit(data, cfg, check_images=False)


def test_view_keeps_all_target_classes_and_preserves_cached_labels(dataset, tmp_path):
    data, cfg = dataset
    path = data / "valid/_annotations.coco.json"
    before = path.read_bytes()
    make_view(data, "valid", tmp_path / "view", cfg, sample=True)
    coco = json.loads((tmp_path / "view/valid/_annotations.coco.json").read_text())
    assert [c["name"] for c in coco["categories"]] == cfg["labels"]["classes"]
    assert len(coco["annotations"]) == 4
    assert (tmp_path / "view/valid/valid_video/1.jpg").is_symlink()
    assert path.read_bytes() == before


def test_score_rejects_unfinished_or_mismatched_run_before_loading_test(dataset, tmp_path):
    _, cfg = dataset
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": cfg}))
    with pytest.raises(ValueError, match="not finished"):
        score(cfg, tmp_path, tmp_path, run)


def test_notebook_has_valid_python_and_only_one_multiclass_candidate():
    notebook = json.loads((ROOT / "notebooks/team1/wh-rfdetr-pseudolabel.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if not source.lstrip().startswith(("!", "%")):
                ast.parse(source)
    cfg = yaml.safe_load(CONFIG.read_text())
    pipeline = yaml.safe_load((ROOT / "configs/perception.yaml").read_text())
    assert cfg["labels"]["classes"] == pipeline["detector"]["classes"]
    assert cfg["model_options"]["resolution"] == cfg["train"]["resolution"]
    assert cfg["labels"]["damaged_train"] == cfg["labels"]["damaged_valid"] == 0


@pytest.mark.parametrize("regresses", [False, True])
def test_initialization_gate_checks_correct_names_resolution_and_regression(
    dataset, tmp_path, monkeypatch, regresses
):
    import sys
    from types import SimpleNamespace

    import numpy as np

    import perception.detector.final_run as final

    data, cfg = dataset
    calls = []

    class Model:
        def __init__(self, **options):
            self.options = options
            self.model = SimpleNamespace(class_names=None)
            self.model_config = SimpleNamespace(pretrain_weights="coco.pth")

    def evaluate(model, *args, **kwargs):
        calls.append(model)
        value = 0.1 if regresses and "num_classes" in model.options else 0.5
        return SimpleNamespace(eval={"precision": np.full((10, 101, 4, 4, 3), value)})

    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRMedium=Model))
    monkeypatch.setattr(final, "coco_start_weights", lambda *args: args[-1])
    monkeypatch.setattr(final, "evaluate", evaluate)
    if regresses:
        with pytest.raises(ValueError, match="BEFORE training"):
            final.sanity(data, cfg, tmp_path / "run")
    else:
        final.sanity(data, cfg, tmp_path / "run")
    assert len(calls) == 2
    assert all(model.options["resolution"] == 704 for model in calls)
    assert calls[1].model.class_names == cfg["labels"]["classes"]
    assert calls[1].options["num_classes"] == 4
    assert (tmp_path / "run/initialization.json").is_file()
