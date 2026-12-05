"""The pipeline's detector: COCO weights by default, a fine-tuned checkpoint when one is given."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from perception.detector.rfdetr_detector import Detector


class FakeModel:
    loaded = []

    def __init__(self, checkpoint="coco"):
        FakeModel.loaded.append(checkpoint)

    @classmethod
    def from_checkpoint(cls, path):
        return cls(path)


class Det:
    """Enough of sv.Detections for the detector: boolean indexing and data."""

    def __init__(self, names):
        self.data = {"class_name": names}

    def __getitem__(self, keep):
        return Det(self.data["class_name"][keep])


@pytest.fixture
def fake_rfdetr(monkeypatch):
    FakeModel.loaded = []
    FakeModel.predict = lambda self, f, threshold: Det(np.array(["person", "box", "chair"], object))
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRMedium=FakeModel))
    monkeypatch.delenv("FACEBLIND_DETECTOR_WEIGHTS", raising=False)


CFG = {"model": "medium", "threshold": 0.2, "classes": ["person", "box"]}


def test_coco_weights_by_default_and_class_names_from_the_model(fake_rfdetr):
    det = Detector(CFG)(np.zeros((4, 4, 3)))
    assert FakeModel.loaded == ["coco"]
    assert list(det.data["cls"]) == ["person", "box"]  # chair is not in `classes`


def test_fine_tuned_weights_from_config_or_server(fake_rfdetr, monkeypatch):
    Detector(CFG | {"weights": "ft.pth"})
    monkeypatch.setenv("FACEBLIND_DETECTOR_WEIGHTS", "/models/detector.pth")
    Detector(CFG)
    assert FakeModel.loaded == ["ft.pth", "/models/detector.pth"]
