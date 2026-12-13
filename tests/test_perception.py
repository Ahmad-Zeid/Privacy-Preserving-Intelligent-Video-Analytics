"""Perception logic that must not regress. Numpy + contracts only (no models, no downloads)."""

from pathlib import Path

import numpy as np
import yaml

from perception.privacy.head_box import HEAD_JOINTS, clip_box, head_box
from perception.tracks_writer import frame_record

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/perception.yaml").read_text())
PRIV = CFG["privacy"]


def _person(head_xy=(100.0, 50.0), head_score=0.9, shoulder_score=0.9):
    """A standing person 200 px tall with the head joints clustered around head_xy."""
    kpts = np.zeros((17, 2))
    scores = np.full(17, 0.9)
    hx, hy = head_xy
    kpts[HEAD_JOINTS] = [[hx, hy], [hx - 5, hy - 5], [hx + 5, hy - 5], [hx - 12, hy], [hx + 12, hy]]
    scores[HEAD_JOINTS] = head_score
    kpts[5], kpts[6] = [hx - 25, hy + 35], [hx + 25, hy + 35]
    scores[[5, 6]] = shoulder_score
    return kpts, scores, np.array([60.0, 30.0, 140.0, 230.0])


def _contains(outer, inner):
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def test_head_box_covers_all_head_joints():
    kpts, scores, person = _person()
    box, from_kpts = head_box(kpts, scores, person, PRIV)
    assert from_kpts
    joints = kpts[HEAD_JOINTS]
    assert _contains(box, [*joints.min(axis=0), *joints.max(axis=0)])


def test_head_box_falls_back_to_top_of_person_when_no_head_joint():
    kpts, scores, person = _person(head_score=0.0)
    box, from_kpts = head_box(kpts, scores, person, PRIV)
    assert not from_kpts
    assert box[0] == person[0] and box[2] == person[2] and box[1] == person[1]  # full width, top


def test_small_person_also_gets_top_of_box_blurred():
    kpts, scores, person = _person(head_xy=(100.0, 120.0))  # pose puts the "head" mid-body
    person = person / 4  # 50 px tall: below small_person_height_px
    kpts = kpts / 4
    box, _ = head_box(kpts, scores, person, PRIV)
    frac = PRIV["head_box"]["fallback_top_fraction"]
    top = [person[0], person[1], person[2], person[1] + frac * 50]
    assert _contains(box, top)


def test_tall_person_keeps_the_pose_head_box_only():
    kpts, scores, person = _person()  # 200 px tall: above small_person_height_px
    box, _ = head_box(kpts, scores, person, PRIV)
    rule_off = {**PRIV, "head_box": {**PRIV["head_box"], "small_person_height_px": 0}}
    np.testing.assert_allclose(box, head_box(kpts, scores, person, rule_off)[0])


def test_stray_head_joint_does_not_inflate_box():
    kpts, scores, person = _person()
    normal, _ = head_box(kpts, scores, person, PRIV)
    kpts[3] = [100.0, 200.0]  # "ear" predicted near the knees
    stray, _ = head_box(kpts, scores, person, PRIV)
    np.testing.assert_allclose(stray[2] - stray[0], normal[2] - normal[0], rtol=0.1)


def test_clip_box():
    np.testing.assert_allclose(clip_box(np.array([-10, -10, 50, 50]), 40, 40), [0, 0, 40, 40])
    assert clip_box(np.array([50, 50, 60, 60]), 40, 40) is None


def test_frame_record_is_contract_valid():
    kpts, scores, _ = _person()
    k = np.full((2, 17, 3), np.nan)
    k[0, :, :2], k[0, :, 2] = kpts, scores
    heads = np.array([[70.0, 20.0, 130.0, 80.0], [np.nan] * 4])
    rec = frame_record(
        "vid",
        30,
        1.0,
        np.array([4, 7]),
        np.array(["person", "backpack"], dtype=object),
        np.array([[60.0, 30.0, 140.0, 230.0], [150.0, 180.0, 190.0, 230.0]]),
        np.array([0.91, 1.0000001]),
        k,
        heads,
    )
    person, bag = rec.tracks
    assert person.kpts is not None and len(person.kpts) == 17 and person.head_bbox is not None
    assert bag.kpts is None and bag.head_bbox is None and bag.score == 1.0


def test_pose_device_uses_the_gpu_only_when_onnxruntime_can(monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytest

    pytest.importorskip("cv2")  # head_blur needs OpenCV, which CI doesn't install
    from perception.privacy.head_blur import pose_device

    assert pose_device("cpu") == "cpu"
    cpu_only = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", cpu_only)
    assert pose_device("auto") == "cpu"
    gpu = SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider", "CPU"])
    monkeypatch.setitem(sys.modules, "onnxruntime", gpu)
    assert pose_device("auto") == "cuda"
