import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")  # P2's code needs the behavior extra (opencv, torch, torchvision)
pytest.importorskip("torchvision")

from behavior.actions import mvit_train as p2  # noqa: E402
from behavior.actions import rgb_runtime as rr  # noqa: E402
from behavior.actions.predict import score_tracks  # noqa: E402
from contracts.schemas import TracksFrame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_crop_box_is_p2s():
    spec = importlib.util.spec_from_file_location("ec", ROOT / "data/scripts/extract_clips.py")
    ec = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(ROOT / "data" / "scripts"))
    try:
        spec.loader.exec_module(ec)
    finally:
        sys.path.remove(str(ROOT / "data" / "scripts"))
    for boxes in (
        [None, [10, 20, 50, 120], [12, 18, 60, 110]],
        [None],
        [[0, 0, 1, 1]],
        [[1900, 1000, 1990, 1100]],
    ):
        assert rr.crop_box(boxes, 1920, 1080, ec.PAD) == ec.crop_box(boxes, 1920, 1080)


def test_centred_grid_matches_p2s_pick_window():
    frames = list(range(100, 100 + 3 * 40, 3))  # 40 frames
    got = rr.centred_grid(frames)
    assert len(got) == p2.GRID
    want = [frames[i] for i in range((40 - 32) // 2, (40 - 32) // 2 + 32)]
    assert got == want
    assert rr.centred_grid(frames[:5]) == frames[:5] + [frames[4]] * 27


def tracks(n=60, persons=(1, 2)):
    out = []
    for i in range(n):
        tr = [{"track_id": p, "cls": "person", "bbox": [10 * p, 10, 10 * p + 40, 110], "score": 0.9,
               "kpts": [[10.0 * p + 5, 20.0, 0.9]] * 17} for p in persons]  # fmt: skip
        out.append(TracksFrame.model_validate(
            {"video_id": "v", "frame": 3 * i, "t": round(i / 10, 3), "tracks": tr}))  # fmt: skip
    return out


class Const:
    cfg = None

    def __call__(self, w):
        return {c: 1 / 8 for c in p2.CLASSES}


def test_windows_end_where_the_keypoint_model_scores():
    rgb, kp = rr.load_cfg()
    frames = tracks()
    m = Const()
    m.cfg = kp
    kp_ends = {(pid, t) for pid, seq in score_tracks(frames, m).items() for t, _ in seq}
    ws = rr.track_windows(frames, rgb, kp, 1920, 1080)
    assert {w.key for w in ws} == kp_ends
    w = ws[0]
    assert len(w.frames) == kp["data"]["frames"] and w.frames == sorted(w.frames)
    assert np.all(np.diff(w.frames) == 3)  # 10 fps grid on a 30 fps video


def test_clip_tensor_is_p2s_input():
    torch = pytest.importorskip("torch")
    crops = [np.full((224, 224, 3), i, np.uint8) for i in range(p2.GRID)]
    x = rr.clip_tensor(crops, "off")
    assert tuple(x.shape) == (3, p2.GRID // p2.STEP, 224, 224)
    assert torch.allclose(x[0, 1, 0, 0], torch.tensor((2 / 255 - p2.MEAN) / p2.STD))
