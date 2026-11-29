"""Keypoint-only action model: graph, window encoding, metrics, fusion (numpy, always run) and the
model, training loop, pipeline predictor and pose extraction (skipped where torch/cv2 are absent,
e.g. in CI). Synthetic data only."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from behavior.actions.fusion import choose_weight, fuse
from behavior.actions.graph import EDGES, L_WRIST, NUM_NODES, OBJ_BR, OBJ_TL, adjacency
from behavior.actions.metrics import accuracy_by_group, macro_f1, per_class_accuracy
from behavior.actions.windows import PoseWindow, encode, height_bin, resample_indices

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/actions/stgcn.yaml").read_text())


def standing_person(t_len=20, x=300.0, hands_up=False, height=170.0, obj=True):
    """A person standing at x (box bottom at y=400), wrists above the head if `hands_up`."""
    k = np.zeros((t_len, 17, 3), np.float32)
    top = 400 - height
    rel_y = np.array(
        [
            0.05,
            0.04,
            0.04,
            0.05,
            0.05,
            0.2,
            0.2,
            0.35,
            0.35,
            0.5,
            0.5,
            0.55,
            0.55,
            0.75,
            0.75,
            0.95,
            0.95,
        ]
    )
    rel_x = np.array(
        [
            0,
            -0.03,
            0.03,
            -0.06,
            0.06,
            -0.12,
            0.12,
            -0.15,
            0.15,
            -0.16,
            0.16,
            -0.08,
            0.08,
            -0.08,
            0.08,
            -0.08,
            0.08,
        ]
    )
    if hands_up:
        rel_y[[9, 10]] = -0.05
    k[:, :, 0] = x + rel_x * height
    k[:, :, 1] = top + rel_y * height
    k[:, :, 2] = 0.9
    pb = np.tile([x - 30, top, x + 30, 400], (t_len, 1)).astype(np.float32)
    ob = np.tile([x + 20, 300, x + 50, 340], (t_len, 1)).astype(np.float32)
    if not obj:
        ob[:] = np.nan
    return PoseWindow(k, pb, ob)


# ------------------------------------------------------------------ numpy parts


def test_graph_is_symmetric_and_links_object_to_wrists():
    a = adjacency()
    assert a.shape == (NUM_NODES, NUM_NODES) == (19, 19)
    assert np.allclose(a, a.T)
    assert a[OBJ_TL, L_WRIST] > 0 and a[OBJ_BR, OBJ_TL] > 0
    assert all(0 <= i < NUM_NODES and 0 <= j < NUM_NODES for i, j in EDGES)


def test_encode_centres_on_hips_and_scales_by_height():
    w = standing_person()
    x = encode(w, 32, 0.3)
    assert x.shape == (3, 32, 19) and x.dtype == np.float32
    mid_hip = (x[:2, 0, 11] + x[:2, 0, 12]) / 2
    assert np.allclose(mid_hip, 0, atol=1e-5)
    # Same pose, twice as large and elsewhere in the image -> same joint encoding.
    far = standing_person(x=900.0, height=340.0)
    assert np.allclose(encode(far, 32, 0.3)[:, :, :17], x[:, :, :17], atol=1e-4)


def test_encode_low_confidence_and_missing_object():
    w = standing_person(obj=False)
    w.kpts[:, 0, 2] = 0.1  # nose unreliable
    x = encode(w, 16, 0.3)
    assert np.all(x[:, :, 0] == 0)
    assert np.all(x[:, :, OBJ_TL:] == 0)


def test_flip_mirrors_left_right_and_keeps_object_corners_ordered():
    w = standing_person()
    x, xf = encode(w, 8, 0.3), encode(w, 8, 0.3, flip=True)
    assert np.allclose(xf[0, :, 5], -x[0, :, 6]) and np.allclose(xf[1, :, 5], x[1, :, 6])
    assert np.all(xf[0, :, OBJ_TL] <= xf[0, :, OBJ_BR])


def test_resample_and_height_bins():
    assert resample_indices(10, 5).tolist() == [1, 3, 5, 7, 9]
    assert len(resample_indices(3, 32)) == 32
    assert [height_bin(h, [100, 200]) for h in (50, 150, 250)] == ["<100", "100-200", ">=200"]


def test_metrics():
    y, p = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 2])
    assert macro_f1(y, y, 3) == 1.0
    assert abs(macro_f1(y, p, 3) - (2 / 3 + 0.8 + 1) / 3) < 1e-9
    assert per_class_accuracy(y, p, ["a", "b", "c", "d"]) == {
        "a": 0.5,
        "b": 1.0,
        "c": 1.0,
        "d": None,
    }
    assert accuracy_by_group(y, p, ["s", "s", "l", "l", "l"]) == {
        "l": {"accuracy": 1.0, "n": 3},
        "s": {"accuracy": 0.5, "n": 2},
    }


def test_fusion_prefers_the_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    good = np.eye(3)[y] * 0.9 + 0.05
    noise = rng.dirichlet(np.ones(3), 200)
    assert choose_weight(good, noise, y) >= 0.5
    assert choose_weight(noise, good, y) <= 0.5
    assert np.allclose(fuse(good, noise, 1.0), good) and np.allclose(fuse(good, noise, 0.0), noise)


# ------------------------------------------------------------------ torch parts


def write_synthetic_poses(pose_dir: Path, n_per_class=12):
    """Two easy classes: hands up ('pick_up') vs hands down ('put_down')."""
    pose_dir.mkdir(parents=True, exist_ok=True)
    i = 0
    for label, up in (("pick_up", True), ("put_down", False)):
        for split, n in (("train", n_per_class), ("val", 4), ("test", 4)):
            for _ in range(n):
                w = standing_person(t_len=20, x=200 + 10 * i, hands_up=up)
                np.savez(
                    pose_dir / f"s{i:03d}.npz",
                    kpts=w.kpts,
                    person_boxes=w.person_boxes,
                    object_boxes=w.object_boxes,
                    frames=np.arange(20),
                    label=label,
                    split=split,
                )
                i += 1


def tiny_cfg(tmp_path: Path) -> Path:
    cfg = yaml.safe_load(yaml.safe_dump(CFG))
    cfg["classes"] = ["pick_up", "put_down"]
    cfg["data"]["frames"] = 16
    cfg["model"].update(channels=[16, 16], strides=[1, 2])
    cfg["train"].update(epochs=30, batch_size=8, num_workers=0, lr=0.01)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_model_forward_shape():
    torch = pytest.importorskip("torch")
    from behavior.actions.stgcn import build_model

    model = build_model(CFG["model"], len(CFG["classes"]))
    x = torch.from_numpy(np.stack([encode(standing_person(), 32, 0.3)] * 2))
    assert model(x).shape == (2, len(CFG["classes"]))


def test_train_learns_easy_classes_and_writes_outputs(tmp_path):
    pytest.importorskip("torch")
    from behavior.actions.train import train

    write_synthetic_poses(tmp_path / "poses")
    res = train(tiny_cfg(tmp_path), tmp_path / "poses", tmp_path / "run", seed=0, device="cpu")
    assert res["test"]["macro_f1"] == 1.0
    assert res["test"]["by_person_height"] == {"100-200": {"accuracy": 1.0, "n": 8}}
    for f in ("best.pt", "metrics.json", "val_probs.npz", "test_probs.npz"):
        assert (tmp_path / "run" / f).exists()


def test_action_model_scores_tracks(tmp_path):
    pytest.importorskip("torch")
    from behavior.actions.predict import ActionModel, score_tracks
    from behavior.actions.train import train
    from contracts.schemas import Track, TracksFrame

    write_synthetic_poses(tmp_path / "poses")
    train(tiny_cfg(tmp_path), tmp_path / "poses", tmp_path / "run", seed=0, device="cpu")
    model = ActionModel.load(tmp_path / "run" / "best.pt")

    w = standing_person(t_len=60, hands_up=True)
    frames = [
        TracksFrame(
            video_id="v",
            frame=i,
            t=i / 10,
            tracks=[
                Track(
                    track_id=1,
                    cls="person",
                    bbox=tuple(w.person_boxes[i]),
                    score=0.9,
                    kpts=[tuple(map(float, k)) for k in w.kpts[i]],
                ),
                Track(track_id=5, cls="backpack", bbox=tuple(w.object_boxes[i]), score=0.9),
            ],
        )
        for i in range(60)
    ]
    scores = score_tracks(frames, model)
    assert set(scores) == {1} and len(scores[1]) >= 3
    t, probs = scores[1][0]
    assert set(probs) == {"pick_up", "put_down"} and abs(sum(probs.values()) - 1) < 1e-3
    assert max(probs, key=probs.get) == "pick_up"


def test_pose_extract_writes_one_file_per_sample_and_resumes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import json

    from behavior.actions.pose_extract import extract

    video = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(10):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    rows = [
        {
            "sample_id": f"s{i}",
            "video": "clip.avi",
            "split": "train",
            "label": "carry",
            "frames": [2, 4, 6],
            "person_boxes": [[1, 1, 20, 40]] * 3,
            "object_boxes": [None, [2, 2, 8, 8], None],
        }
        for i in range(2)
    ]
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))

    def fake_pose(frame, box):
        assert frame.shape == (48, 64, 3)
        return np.full((17, 3), 0.5, np.float32)

    assert extract(manifest, tmp_path, tmp_path / "poses", fake_pose) == 2
    z = np.load(tmp_path / "poses" / "s0.npz")
    assert z["kpts"].shape == (3, 17, 3) and np.isnan(z["object_boxes"][0]).all()
    assert str(z["label"]) == "carry"
    assert extract(manifest, tmp_path, tmp_path / "poses", fake_pose) == 0  # resumes


def test_object_nodes_can_be_switched_off():
    x = encode(standing_person(), 8, 0.3, use_object=False)
    assert np.all(x[:, :, OBJ_TL:] == 0)
    assert CFG["data"]["object_nodes"] is True
