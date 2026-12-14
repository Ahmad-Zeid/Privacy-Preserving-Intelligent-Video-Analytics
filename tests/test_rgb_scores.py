"""P2 runtime RGB scores: same time grid as the keypoint model, valid JSONL for fusion."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # CI installs the base extra only
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from behavior.actions import rgb_scores  # noqa: E402
from behavior.actions.mvit_train import CLASSES  # noqa: E402

DC = {"frames": 32, "fps": 10}
IC = {"stride_s": 1.0, "min_pose_frames": 8}


def _frames(times, box, pid=7):
    return [
        SimpleNamespace(t=t, tracks=[SimpleNamespace(track_id=pid, cls="person", bbox=box)])
        for t in times
    ]


class _Fake(torch.nn.Module):
    """Stands in for MViTv2-S: checks the input shape, returns fixed logits."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        assert tuple(x.shape[1:]) == (3, 16, 224, 224)
        return torch.arange(len(CLASSES), dtype=torch.float32).repeat(len(x), 1) + self.w


def test_grid_matches_the_keypoint_model():
    times = np.round(np.arange(0, 6.0, 0.1), 3)
    boxes = np.tile([10.0, 10.0, 50.0, 90.0], (len(times), 1))
    plan = list(rgb_scores.plan_windows(times, boxes, DC, IC))
    t0, t1 = times[0], times[-1]
    ends = list(np.arange(min(t0 + rgb_scores.window_seconds(DC), t1), t1, 1.0)) + [t1]
    assert [p[0] for p in plan] == [round(float(e), 3) for e in ends]
    t_end, grid, gb = plan[0]
    assert len(grid) == 32 and abs(grid[-1] - t_end) < 1e-9 and all(b is not None for b in gb)


def test_short_or_sparse_tracks_are_skipped():
    times = np.array([0.0, 0.1, 0.2])  # 3 grid points with a box < min_pose_frames
    boxes = np.tile([10.0, 10.0, 50.0, 90.0], (3, 1))
    assert list(rgb_scores.plan_windows(times, boxes, DC, IC)) == []


def test_crop_box_pads_and_clips():
    assert rgb_scores.crop_box([[10, 10, 50, 90], None], 100, 100) == (2, 0, 58, 100)


def test_score_video_writes_fusion_lines(tmp_path):
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for i in range(180):  # 6 s at 30 fps
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.rectangle(img, (40 + i // 10, 20), (80 + i // 10, 100), (200, 120, 60), -1)
        out.write(img)
    out.release()
    frames = _frames(list(np.round(np.arange(0, 6.0, 0.1), 3)), [40.0, 20.0, 80.0, 100.0])
    scores = rgb_scores.score_video(video, frames, _Fake(), True, DC, IC, batch=2)
    assert list(scores) == [7]
    ts = [t for t, _ in scores[7]]
    assert ts == sorted(ts) and len(ts) == 4
    for _, probs in scores[7]:
        assert list(probs) == CLASSES and abs(sum(probs.values()) - 1) < 1e-3
    path = tmp_path / "rgb_scores.jsonl"
    rgb_scores.write_action_scores(scores, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 4 and set(rows[0]) == {"track_id", "t", "probs"}
