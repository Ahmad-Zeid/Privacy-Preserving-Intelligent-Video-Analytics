"""Safety checks for active-learning runs: a GPU, a sound starting model, no leftover old runs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from perception.active_learning.checks import (
    StartCheckError,
    judge_start,
    named,
    refuse_old_trial,
    require_gpu,
)

CLASSES = ["person", "backpack", "handbag", "suitcase"]


# --- GPU -------------------------------------------------------------------------------------


def test_no_gpu_stops_with_how_to_get_one():
    with pytest.raises(RuntimeError, match="T4 GPU"):
        require_gpu(cuda_available=lambda: False, device_name=lambda: "")


def test_a_gpu_gives_its_name():
    assert require_gpu(cuda_available=lambda: True, device_name=lambda: "Tesla T4") == "Tesla T4"


# --- epoch 0: the starting model against plain COCO -----------------------------------------


def test_a_start_near_coco_passes_and_is_recorded():
    got = judge_start(start=0.27, coco=0.29, share=0.8)
    assert got["passed"] is True and got["ratio"] == pytest.approx(0.27 / 0.29, abs=1e-4)
    assert got["start_AP"] == 0.27 and got["coco_AP"] == 0.29 and got["share"] == 0.8


def test_a_start_far_below_coco_stops_with_both_numbers():
    with pytest.raises(StartCheckError, match=r"0\.012.*0\.29"):
        judge_start(start=0.012, coco=0.29, share=0.8)  # the off-by-one coco_start run


@pytest.mark.parametrize("coco", [None, 0.0])
def test_coco_scoring_nothing_cannot_be_judged(coco):
    with pytest.raises(StartCheckError, match="plain COCO"):
        judge_start(start=0.2, coco=coco, share=0.8)


def test_start_predictions_are_named_by_rfdetr_label_order_and_the_spare_row_dropped():
    det = SimpleNamespace(
        xyxy=np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]], float),
        confidence=np.array([0.9, 0.8, 0.7]),
        class_id=np.array([0, 4, 2]),  # 4 = the spare last row: no class
        data={},
    )
    model = SimpleNamespace(predict=lambda image, threshold: det)
    got = named(model, CLASSES).predict("picture", threshold=0.001)
    assert list(got.data["class_name"]) == ["person", "handbag"]
    assert got.confidence.tolist() == [0.9, 0.7] and got.xyxy.shape == (2, 4)


# --- leftover trial runs from older code --------------------------------------------------


RUNS = ["al-v1-trial-unfrozen", "al-v1-trial-frozen"]


def test_an_empty_or_new_trial_folder_is_fine(tmp_path):
    refuse_old_trial(tmp_path / "missing", RUNS)
    (tmp_path / "trial").mkdir()
    refuse_old_trial(tmp_path / "trial", RUNS)


def test_a_run_folder_without_a_passed_start_check_is_refused(tmp_path):
    (tmp_path / "trial" / RUNS[0]).mkdir(parents=True)
    (tmp_path / "trial" / RUNS[0] / "last.ckpt").write_bytes(b"old")
    with pytest.raises(ValueError, match="Delete the folder"):
        refuse_old_trial(tmp_path / "trial", RUNS)
    (tmp_path / "trial/start_check.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="Delete the folder"):
        refuse_old_trial(tmp_path / "trial", RUNS)


def test_run_folders_after_a_passed_start_check_continue(tmp_path):
    (tmp_path / "trial" / RUNS[0]).mkdir(parents=True)
    (tmp_path / "trial/start_check.json").write_text(json.dumps({"passed": True}))
    refuse_old_trial(tmp_path / "trial", RUNS)
