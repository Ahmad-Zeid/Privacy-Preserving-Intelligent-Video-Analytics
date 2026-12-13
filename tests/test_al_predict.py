"""RF-DETR boxes on pool frames for the model-based strategies (fake model, no download)."""

import json
from types import SimpleNamespace

import numpy as np
import yaml

from perception.active_learning.predict import predict_frames, threshold, to_dets
from perception.labeling.sam3_labels import REPO

CFG = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
CLASSES, MERGE = CFG["classes"], CFG["merge"]


def det(names, scores):
    """What RF-DETR's predict returns for one picture (an sv.Detections-like object)."""
    n = len(names)
    xyxy = np.array([[1.0, 2.0, 11.0, 22.0]] * n).reshape(-1, 4)
    return SimpleNamespace(xyxy=xyxy, confidence=np.array(scores), data={"class_name": names})


def test_to_dets_keeps_the_4_classes_and_merges_briefcase_into_handbag():
    d = det(["person", "car", "briefcase", "suitcase"], [0.9, 0.8, 0.3, 0.1])
    got = to_dets(d.xyxy, d.confidence, d.data["class_name"], CLASSES, MERGE)
    assert got["labels"] == ["person", "handbag", "suitcase"]
    assert got["scores"] == [0.9, 0.3, 0.1]
    assert got["boxes"][0] == [1.0, 2.0, 11.0, 22.0]


def test_threshold_is_the_lowest_score_any_strategy_looks_at():
    assert threshold(CFG) == 0.05  # least_confident.min_score, below every student threshold


class FakeModel:
    def __init__(self, fail_after=None):
        self.batches, self.fail_after = [], fail_after

    def predict(self, images, threshold):
        if self.fail_after is not None and len(self.batches) == self.fail_after:
            raise RuntimeError("Colab disconnected")
        self.batches.append(list(images))
        self.threshold = threshold
        return [det(["person"], [0.5]) for _ in images]


FRAMES = [f"clip{c}/{i:05d}.jpg" for c in "AB" for i in (0, 150, 300)]


def test_every_frame_is_predicted_in_batches(tmp_path):
    model = FakeModel()
    cfg = CFG | {"predict_batch": 4}
    got = predict_frames(None, tmp_path, FRAMES, cfg, tmp_path / "p.json", model, read=str)
    assert list(got) == FRAMES
    assert [len(b) for b in model.batches] == [4, 2]
    assert model.batches[0][0] == str(tmp_path / FRAMES[0])
    assert model.threshold == 0.05
    assert not (tmp_path / "p.part.json").exists()  # finished: no partial file left


def test_a_disconnect_keeps_the_saved_part_and_continues_from_it(tmp_path):
    cfg = CFG | {"predict_batch": 2}
    cache = tmp_path / "p.json"
    first = FakeModel(fail_after=2)
    try:
        predict_frames(None, tmp_path, FRAMES, cfg, cache, first, read=str, save_every=2)
    except RuntimeError:
        pass
    assert len(json.loads((tmp_path / "p.part.json").read_text())) == 4
    second = FakeModel()
    got = predict_frames(None, tmp_path, FRAMES, cfg, cache, second, read=str, save_every=2)
    assert [len(b) for b in second.batches] == [2]  # only the 2 frames not saved yet
    assert list(got) == FRAMES
