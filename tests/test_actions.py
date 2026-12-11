"""Keypoint action models (ST-GCN Pose, ST-GCN Pose + Object).

Numpy parts always run: graphs, windowing on real timestamps, label-free object selection,
train/deploy parity, metrics, fusion guards, split leakage checks. Torch/cv2 parts skip where those
are absent (CI). Synthetic data only."""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from behavior.actions.fusion import choose_weight, fuse, load_aligned
from behavior.actions.graph import COCO_EDGES, L_WRIST, OBJ_BR, OBJ_TL, adjacency
from behavior.actions.metrics import by_group, macro_f1, per_class_accuracy
from behavior.actions.pose_extract import read_manifest, split_report
from behavior.actions.windows import (
    build_window,
    encode,
    height_bin,
    select_object,
    training_t_end,
)

ROOT = Path(__file__).resolve().parents[1]
POSE = yaml.safe_load((ROOT / "configs/actions/stgcn_pose.yaml").read_text())
POSE_OBJ = yaml.safe_load((ROOT / "configs/actions/stgcn_pose_object.yaml").read_text())
FPS = 10


def person_seq(n=40, x=300.0, hands_up=False, height=170.0, t0=0.0, fps=FPS):
    """A standing person at x (feet at y=400): times, kpts (n,17,3), boxes (n,4)."""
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
    k = np.zeros((n, 17, 3), np.float32)
    k[:, :, 0] = x + rel_x * height
    k[:, :, 1] = top + rel_y * height
    k[:, :, 2] = 0.9
    boxes = np.tile([x - 30, top, x + 30, 400], (n, 1)).astype(np.float32)
    times = t0 + np.arange(n) / fps
    return times, k, boxes


def bag_near(boxes, dx=20.0):
    """One candidate per frame: a bag at the person's feet, plus NaN padding."""
    c = np.full((len(boxes), 2, 4), np.nan, np.float32)
    c[:, 0] = np.stack([boxes[:, 2] + dx - 30, boxes[:, 3] - 40, boxes[:, 2] + dx, boxes[:, 3]], 1)
    return c


# ------------------------------------------------------------------ configs and graphs


def test_pose_and_pose_object_configs_differ_only_in_object_nodes():
    a, b = dict(POSE), dict(POSE_OBJ)
    assert a["data"]["object_nodes"] is False and b["data"]["object_nodes"] is True
    for cfg in (a, b):
        cfg.pop("run_name")
        cfg["data"] = {k: v for k, v in cfg["data"].items() if k != "object_nodes"}
    assert a == b  # same classes, windows, model and training settings
    perception = yaml.safe_load((ROOT / "configs/perception.yaml").read_text())
    assert POSE["data"]["fps"] == perception["sample_fps"]  # one time scale with Team 1
    assert POSE["data"]["min_keypoint_conf"] == perception["privacy"]["keypoint_threshold"]


def test_graphs():
    a17, a19 = adjacency(False), adjacency(True)
    assert a17.shape == (17, 17) and a19.shape == (19, 19)
    assert np.allclose(a17, a17.T) and np.allclose(a19, a19.T)
    assert a19[OBJ_TL, L_WRIST] > 0 and a19[OBJ_BR, OBJ_TL] > 0
    assert len(COCO_EDGES) == 19 and all(i < 17 and j < 17 for i, j in COCO_EDGES)


# ------------------------------------------------------------------ windows


def test_window_uses_timestamps_and_keeps_dropped_frames_as_gaps():
    times, k, b = person_seq(40)
    keep = np.ones(40, bool)
    keep[10:20] = False  # 1 s of dropped frames
    jitter = times[keep] + np.random.default_rng(0).uniform(-0.02, 0.02, keep.sum())
    w = build_window(jitter, k[keep], b[keep], None, t_end=3.9, data_cfg=POSE["data"])
    assert w.kpts.shape == (32, 17, 3)
    observed = np.isfinite(w.kpts[:, 0, 0])
    grid = 3.9 - np.arange(31, -1, -1) / FPS
    assert not observed[(grid > 0.95) & (grid < 1.95)].any()  # the gap stays a gap (no squashing)
    assert observed[grid >= 2.05].all()
    assert w.pose_frames() == observed.sum()


def test_training_window_placement():
    w = (POSE["data"]["frames"] - 1) / FPS  # 3.1 s
    assert training_t_end(0.0, 10.0, POSE["data"], None) == pytest.approx((w + 10.0) / 2)
    assert training_t_end(0.0, 1.0, POSE["data"], None) == pytest.approx((1.0 + w) / 2)
    rng = np.random.default_rng(0)
    ends = [training_t_end(0.0, 10.0, POSE["data"], rng) for _ in range(200)]
    assert min(ends) >= w - 1e-9 and max(ends) <= 10.0  # long activity: window stays inside it


def test_object_selection_is_label_free_nearest_within_range():
    assert "label" not in inspect.signature(select_object).parameters
    person = np.array([270, 230, 330, 400], np.float32)  # 170 px tall: 100 px = 1 m
    near = [340, 360, 370, 400]
    far = [600, 360, 630, 400]  # 3 m away
    cands = np.array([far, [np.nan] * 4, near], np.float32)
    assert np.allclose(select_object(person, cands, 1.5, 1.7), near)
    assert np.allclose(select_object(person, cands[::-1], 1.5, 1.7), near)  # order-invariant
    assert select_object(person, np.array([far], np.float32), 1.5, 1.7) is None
    assert select_object(person, np.zeros((0, 4), np.float32), 1.5, 1.7) is None


def test_pose_only_model_never_sees_object_information():
    times, k, b = person_seq(40)
    w_obj = build_window(times, k, b, bag_near(b), 3.9, POSE["data"])
    w_none = build_window(times, k, b, None, 3.9, POSE["data"])
    x1 = encode(w_obj, 0.3, use_object=False)
    x2 = encode(w_none, 0.3, use_object=False)
    assert x1.shape == (3, 32, 17) and np.array_equal(x1, x2)
    xo = encode(build_window(times, k, b, bag_near(b), 3.9, POSE_OBJ["data"]), 0.3, use_object=True)
    assert xo.shape == (3, 32, 19) and (xo[2, :, OBJ_TL] == 1).all()


def test_encode_normalisation_and_flip():
    times, k, b = person_seq(40)
    x = encode(build_window(times, k, b, None, 3.9, POSE["data"]), 0.3, use_object=False)
    assert np.allclose((x[:2, 0, 11] + x[:2, 0, 12]) / 2, 0, atol=1e-5)
    t2, k2, b2 = person_seq(40, x=900.0, height=340.0)  # bigger, elsewhere -> same encoding
    x2 = encode(build_window(t2, k2, b2, None, 3.9, POSE["data"]), 0.3, use_object=False)
    assert np.allclose(x, x2, atol=1e-4)
    k_low = k.copy()
    k_low[:, 0, 2] = 0.1
    xl = encode(build_window(times, k_low, b, None, 3.9, POSE["data"]), 0.3, use_object=False)
    assert np.all(xl[:, :, 0] == 0)  # low-confidence joint dropped
    w = build_window(times, k, b, bag_near(b), 3.9, POSE_OBJ["data"])
    x, xf = encode(w, 0.3, True), encode(w, 0.3, True, flip=True)
    assert np.allclose(xf[0, :, 5], -x[0, :, 6]) and np.allclose(xf[1, :, 5], x[1, :, 6])
    assert np.all(xf[0, :, OBJ_TL] <= xf[0, :, OBJ_BR])


def test_height_bins():
    assert [height_bin(h, [100, 200]) for h in (50, 150, 250)] == ["<100", "100-200", ">=200"]


# ------------------------------------------------------------------ metrics, fusion, split


def test_macro_f1_counts_predictions_into_absent_classes():
    y, p = np.array([0, 0, 0, 0]), np.array([0, 0, 1, 1])
    assert macro_f1(y, p, 2) == pytest.approx((2 / 3 + 0) / 2)  # scikit-learn's value
    y, p = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 2])
    assert macro_f1(y, p, 3) == pytest.approx((2 / 3 + 0.8 + 1) / 3)
    assert macro_f1(y, y, 3) == 1.0
    assert per_class_accuracy(y, p, list("abcd")) == {"a": 0.5, "b": 1.0, "c": 1.0, "d": None}


def test_size_breakdown_reports_support_and_class_mix():
    y, p = np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 1])
    r = by_group(y, p, ["s", "s", "l", "l", "l"], ["a", "b"], min_n=3)
    assert r["s"] == {"n": 2, "accuracy": 0.5, "macro_f1": None, "class_support": {"a": 2, "b": 0}}
    assert r["l"]["n"] == 3 and r["l"]["macro_f1"] == 1.0


def write_probs(d: Path, split, ids, ends, probs, labels, classes=("a", "b", "c")):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / f"{split}_probs.npz",
        sample_ids=np.array(ids),
        window_ends=np.array(ends),
        probs=probs,
        labels=np.array(labels),
        classes=np.array(classes),
    )


def test_fusion_weight_and_guards(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    good, noise = np.eye(3)[y] * 0.9 + 0.1 / 3, rng.dirichlet(np.ones(3), 200)
    assert choose_weight(good, noise, y) >= 0.5 and choose_weight(noise, good, y) <= 0.5
    assert np.allclose(fuse(good, noise, 1.0), good)

    ids = [f"s{i}" for i in range(200)]
    write_probs(tmp_path / "a", "val", ids, np.zeros(200), good, y)
    write_probs(tmp_path / "b", "val", ids[:150], np.zeros(150), noise[:150], y[:150])
    *_, (empty_a, empty_b), dropped = load_aligned(tmp_path / "a", tmp_path / "b", "val")
    assert dropped == {"only_a": 50, "only_b": 0} and not empty_a.any() and len(empty_b) == 150
    write_probs(tmp_path / "c", "val", ids, np.ones(200), noise, y)  # different windows
    with pytest.raises(ValueError, match="different windows"):
        load_aligned(tmp_path / "a", tmp_path / "c", "val")
    write_probs(tmp_path / "d", "val", ids, np.zeros(200), noise * 5, y)  # not probabilities
    with pytest.raises(ValueError, match="probabilities"):
        load_aligned(tmp_path / "a", tmp_path / "d", "val")
    write_probs(tmp_path / "e", "val", ids, np.zeros(200), noise, (y + 1) % 3)
    with pytest.raises(ValueError, match="true label"):
        load_aligned(tmp_path / "a", tmp_path / "e", "val")


def manifest_row(i, video="v1.avi", split="train", frames=(0, 3, 6), **extra):
    row = {
        "sample_id": f"s{i}",
        "video": video,
        "split": split,
        "label": "carry",
        "frames": list(frames),
        "person_boxes": [[1, 1, 20, 40]] * len(frames),
        "object_candidates": [[]] * len(frames),
        "object_source": "none",
    }
    row.update(extra)
    return row


def test_manifest_refuses_label_linked_objects(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps(manifest_row(0, object_boxes=[None, None, None])))
    with pytest.raises(ValueError, match="leaks the label"):
        read_manifest(m)
    m.write_text(json.dumps(manifest_row(0, object_source="oracle")))
    with pytest.raises(ValueError, match="object_source"):
        read_manifest(m)


def test_split_report_flags_shared_videos_and_overlaps():
    rows = [
        manifest_row(0, "v1", "train", (0, 30)),
        manifest_row(1, "v1", "test", (20, 50)),
        manifest_row(2, "v2", "train"),
        manifest_row(3, "v3", "val"),
    ]
    r = split_report(rows)
    assert r["videos_in_multiple_splits"] == ["v1"]
    assert r["overlapping_windows_across_splits"] == [("s0", "s1")]
    assert split_report(rows[2:]) == {
        "videos_in_multiple_splits": [],
        "overlapping_windows_across_splits": [],
    }


# ------------------------------------------------------------------ torch parts


def write_pose_npz(d: Path, sid, split, label, times, k, b, cands, video="v.avi"):
    np.savez(
        d / f"{sid}.npz",
        times=times,
        kpts=k,
        person_boxes=b,
        object_candidates=cands,
        frames=np.round(times * 30).astype(int),
        label=label,
        split=split,
        video=video,
        object_source="detector",
        pose_model="rtmpose-m-test",
    )


def write_synthetic_poses(d: Path, n_train=12):
    """Two easy classes: hands up ('pick_up') vs hands down ('put_down'), 4 s each."""
    d.mkdir(parents=True, exist_ok=True)
    i = 0
    for label, up in (("pick_up", True), ("put_down", False)):
        for split, n in (("train", n_train), ("val", 4), ("test", 4)):
            for _ in range(n):
                times, k, b = person_seq(40, x=200 + 10 * i, hands_up=up)
                write_pose_npz(d, f"s{i:03d}", split, label, times, k, b, bag_near(b), f"v{i}.avi")
                i += 1


def tiny_cfg(tmp_path: Path, base: dict) -> Path:
    cfg = yaml.safe_load(yaml.safe_dump(base))
    cfg["classes"] = ["pick_up", "put_down"]
    cfg["model"].update(channels=[16, 16], strides=[1, 2])
    cfg["train"].update(epochs=30, batch_size=8, num_workers=0, lr=0.01)
    path = tmp_path / f"{base['run_name']}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def tracks_from(times, k, b, cands, drop=()):
    from contracts.schemas import Track, TracksFrame

    frames = []
    for i, t in enumerate(times):
        if i in drop:
            continue
        tr = [
            Track(
                track_id=1,
                cls="person",
                bbox=tuple(map(float, b[i])),
                score=0.9,
                kpts=[tuple(map(float, j)) for j in k[i]],
            )
        ]
        tr += [
            Track(track_id=5 + j, cls="backpack", bbox=tuple(map(float, c)), score=0.9)
            for j, c in enumerate(cands[i])
            if np.isfinite(c).all()
        ]
        frames.append(TracksFrame(video_id="v", frame=i, t=float(t), tracks=tr))
    return frames


@pytest.mark.parametrize("cfg", [POSE, POSE_OBJ], ids=["pose", "pose_object"])
def test_training_and_deployment_paths_give_identical_tensors(tmp_path, cfg):
    pytest.importorskip("torch")
    from behavior.actions.dataset import PoseSample
    from behavior.actions.predict import person_sequences

    times, k, b = person_seq(40, hands_up=True)
    cands = bag_near(b)
    write_pose_npz(tmp_path, "s0", "test", "pick_up", times, k, b, cands)
    sample = PoseSample(tmp_path / "s0.npz")
    t_end, w_train = sample.window(cfg["data"])  # evaluation path (centred window)
    s = person_sequences(tracks_from(times, k, b, cands))[1]  # deployment path, same observations
    w_deploy = build_window(s["times"], s["kpts"], s["boxes"], s["objs"], t_end, cfg["data"])
    dc = cfg["data"]
    x_train = encode(w_train, dc["min_keypoint_conf"], dc["object_nodes"])
    x_deploy = encode(w_deploy, dc["min_keypoint_conf"], dc["object_nodes"])
    assert np.array_equal(x_train, x_deploy)


@pytest.mark.parametrize("base", [POSE, POSE_OBJ], ids=["pose", "pose_object"])
def test_each_configuration_trains_from_scratch(tmp_path, base):
    pytest.importorskip("torch")
    from behavior.actions.train import train

    write_synthetic_poses(tmp_path / "poses")
    res = train(
        tiny_cfg(tmp_path, base),
        tmp_path / "poses",
        tmp_path / "run",
        seed=0,
        device="cpu",
        eval_test=True,
    )
    assert res["test"]["macro_f1"] == 1.0
    assert res["test"]["support"] == {"pick_up": 4, "put_down": 4}
    assert res["test"]["confusion_matrix"] == [[4, 0], [0, 4]]
    assert res["test"]["by_person_height"]["100-200"]["n"] == 8
    assert len(res["data"]["fingerprint"]) == 16 and res["data"]["object_sources"] == ["detector"]
    assert res["data"]["split_leakage"]["videos_in_multiple_splits"] == []
    assert {"commit", "dirty", "env", "config"} <= set(res)
    for f in ("best.pt", "config.yaml", "metrics.json", "val_probs.npz", "test_probs.npz"):
        assert (tmp_path / "run" / f).exists()
    import torch

    sd = torch.load(tmp_path / "run" / "best.pt")["state_dict"]
    nodes = 19 if base["data"]["object_nodes"] else 17
    assert sd["data_bn.weight"].shape[0] == 3 * nodes  # the pose model's graph has no object nodes


def test_action_model_scores_tracks_with_dropped_frames(tmp_path):
    pytest.importorskip("torch")
    from behavior.actions.predict import ActionModel, score_tracks
    from behavior.actions.train import train

    write_synthetic_poses(tmp_path / "poses")
    train(tiny_cfg(tmp_path, POSE), tmp_path / "poses", tmp_path / "run", seed=0, device="cpu")
    model = ActionModel.load(tmp_path / "run" / "best.pt")
    times, k, b = person_seq(60, hands_up=True)
    scores = score_tracks(tracks_from(times, k, b, bag_near(b), drop=range(20, 25)), model)
    assert set(scores) == {1} and len(scores[1]) >= 3
    t, probs = scores[1][0]
    assert set(probs) == {"pick_up", "put_down"} and abs(sum(probs.values()) - 1) < 1e-3
    assert max(probs, key=probs.get) == "pick_up"


def test_pose_extract_writes_timestamps_and_resumes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from behavior.actions.pose_extract import extract

    video = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(12):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    rows = [
        manifest_row(
            i,
            "clip.avi",
            frames=(0, 3, 6, 9),
            object_source="detector",
            object_candidates=[[], [[2, 2, 8, 8]], [], [[2, 2, 8, 8], [9, 9, 12, 12]]],
        )
        for i in range(2)
    ]
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))

    def fake_pose(frame, box):
        assert frame.shape == (48, 64, 3)
        return np.full((17, 3), 0.5, np.float32)

    assert extract(manifest, tmp_path, tmp_path / "poses", fake_pose) == 2
    z = np.load(tmp_path / "poses" / "s0.npz")
    assert np.allclose(z["times"], [0, 0.1, 0.2, 0.3])  # 30 fps video, every 3rd frame = 10 fps
    assert z["kpts"].shape == (4, 17, 3) and z["object_candidates"].shape == (4, 2, 4)
    assert np.isnan(z["object_candidates"][0]).all() and str(z["object_source"]) == "detector"
    assert extract(manifest, tmp_path, tmp_path / "poses", fake_pose) == 0  # resumes


@pytest.mark.parametrize("cfg", ["stgcn_pose", "stgcn_pose_object"])
def test_classes_match_p2_order(cfg):
    """Late fusion aligns P1 and P2 probabilities by index: same classes, same order as P2."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from behavior.actions.clip_loader import LABEL_TO_IDX

    classes = yaml.safe_load((ROOT / "configs" / "actions" / f"{cfg}.yaml").read_text())["classes"]
    assert classes == sorted(LABEL_TO_IDX, key=LABEL_TO_IDX.get)


def _index_video(path, n):
    """MJPG video whose frame i is a flat image of grey level (i * 7) % 250 + 3."""
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 24))
    for i in range(n):
        vw.write(np.full((24, 32, 3), (i * 7) % 250 + 3, np.uint8))
    vw.release()


def test_read_frames_seek_matches_sequential(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from behavior.actions.pose_extract import read_frames

    _index_video(tmp_path / "v.avi", 700)
    wanted = [3, 6, 9, 400, 403, 690]
    got = {}
    for gap in (None, 50):
        cap = cv2.VideoCapture(str(tmp_path / "v.avi"))
        got[gap] = [(f, int(round(img.mean()))) for f, img in read_frames(cap, wanted, gap)]
        cap.release()
    assert got[None] == got[50]
    # JPEG shifts flat grey by ~1 level; levels of neighbouring frames differ by 7
    assert all(abs(g - ((f * 7) % 250 + 3)) <= 2 for f, g in got[None])
    assert [f for f, _ in got[None]] == wanted


def test_pose_extract_streams_saves_activity_span_and_ignores_seek(tmp_path):
    pytest.importorskip("cv2")
    from behavior.actions.pose_extract import extract

    _index_video(tmp_path / "clip.avi", 700)
    rows = [
        {
            **manifest_row(0, "clip.avi", frames=(0, 3, 6, 9), object_source="none"),
            "activity_span": [3, 6],
        },
        manifest_row(1, "clip.avi", frames=(600, 603, 606, 609), object_source="none"),
    ]
    rows[1]["person_boxes"][1] = None
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))

    def grey_pose(frame, box):  # the frame's grey level shows WHICH frame pose ran on
        return np.full((17, 3), float(frame.mean()), np.float32)

    out = {}
    for gap in (None, 100):
        assert extract(manifest, tmp_path, tmp_path / f"p{gap}", grey_pose, seek_gap=gap) == 2
        out[gap] = [np.load(tmp_path / f"p{gap}" / f"s{i}.npz") for i in range(2)]
    for a, b in zip(out[None], out[100], strict=True):
        assert np.array_equal(a["kpts"], b["kpts"], equal_nan=True)
    z0, z1 = out[100]
    assert np.allclose(z0["activity_t"], [0.1, 0.2]) and np.isnan(z1["activity_t"]).all()
    assert np.isnan(z1["kpts"][1]).all()  # no box -> no pose
    assert np.allclose(z1["kpts"][2, 0, 0], (606 * 7) % 250 + 3, atol=2)


def test_meva_urls_try_end_then_start_hour():
    from behavior.actions.pose_extract import meva_urls

    urls = meva_urls("meva/2018-03-07.16-55-00.17-00-00.bus.G331.r13.avi")
    assert urls == [
        "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/17/"
        "2018-03-07.16-55-00.17-00-00.bus.G331.r13.avi",
        "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/16/"
        "2018-03-07.16-55-00.17-00-00.bus.G331.r13.avi",
    ]


def test_development_runs_never_score_test(tmp_path):
    pytest.importorskip("torch")
    from behavior.actions.train import train

    write_synthetic_poses(tmp_path / "poses")
    res = train(
        tiny_cfg(tmp_path, POSE), tmp_path / "poses", tmp_path / "run", seed=0, device="cpu"
    )
    assert res["test"] is None and res["eval_test"] is False and res["val"]["n"] == 8
    assert not (tmp_path / "run" / "test_probs.npz").exists()


def test_window_is_placed_on_the_annotated_activity(tmp_path):
    pytest.importorskip("torch")  # dataset.py imports torch; CI installs no torch
    from behavior.actions.dataset import PoseSample
    from behavior.actions.windows import window_seconds

    times, k, b = person_seq(40, hands_up=True)  # 4 s of frames at 10 fps
    write_pose_npz(tmp_path, "s0", "val", "pick_up", times, k, b, bag_near(b))
    z = dict(np.load(tmp_path / "s0.npz"))
    np.savez(tmp_path / "s1.npz", **{**z, "activity_t": np.array([3.0, 3.5])})
    dc = POSE["data"]
    old, new = PoseSample(tmp_path / "s0.npz"), PoseSample(tmp_path / "s1.npz")
    assert old.activity_t == (float(times[0]), float(times[-1]))  # no span saved: frame span
    t_end, _ = new.window(dc)
    w = window_seconds(dc)
    assert abs((t_end - w / 2) - 3.25) < 1e-6  # centred on the activity's middle


def test_min_pose_points_drops_unposed_windows_in_every_split(tmp_path):
    pytest.importorskip("torch")
    from behavior.actions.dataset import PoseClips

    times, k, b = person_seq(40, hands_up=True)
    write_pose_npz(tmp_path, "posed", "val", "pick_up", times, k, b, bag_near(b))
    write_pose_npz(
        tmp_path, "empty", "val", "pick_up", times, np.full_like(k, np.nan), b, bag_near(b)
    )
    keep_all = PoseClips(tmp_path, "val", ["pick_up"], POSE["data"])
    filt = PoseClips(tmp_path, "val", ["pick_up"], {**POSE["data"], "min_pose_points": 8})
    assert len(keep_all) == 2 and keep_all.dropped["n"] == 0
    assert filt.sample_ids == ["posed"] and filt.dropped["n"] == 1


def test_empty_skeletons_never_train_and_abstain_in_evaluation(tmp_path):
    torch = pytest.importorskip("torch")
    from behavior.actions.dataset import PoseClips
    from behavior.actions.train import evaluate, predictions

    times, k, b = person_seq(40, hands_up=True)
    for split in ("train", "val"):
        write_pose_npz(tmp_path, f"posed_{split}", split, "pick_up", times, k, b, bag_near(b))
        nan = np.full_like(k, np.nan)
        write_pose_npz(tmp_path, f"empty_{split}", split, "pick_up", times, nan, b, bag_near(b))
    tr = PoseClips(tmp_path, "train", ["pick_up", "put_down"], POSE["data"], train=True)
    assert tr.sample_ids == ["posed_train"] and tr.dropped["empty"] == 1
    torch.manual_seed(0)
    x, _ = tr[0]
    assert x.abs().sum() > 0  # the random training window is never all-empty
    va = PoseClips(tmp_path, "val", ["pick_up", "put_down"], POSE["data"])
    assert va.sample_ids == ["empty_val", "posed_val"] and va.empty.tolist() == [True, False]
    probs = np.array([[0.5, 0.5], [0.9, 0.1]], np.float32)
    assert predictions(probs, va).tolist() == [-1, 0]
    r = evaluate(probs, va, ["pick_up", "put_down"])
    assert r["n"] == 2 and r["n_empty_abstained"] == 1 and r["accuracy"] == 0.5


def test_abstentions_lower_recall_without_a_false_positive():
    y, pred = np.array([0, 0, 1]), np.array([-1, 0, 1])
    assert per_class_accuracy(y, pred, ["a", "b"]) == {"a": 0.5, "b": 1.0}
    # a: precision 1, recall 0.5 -> F1 2/3; b: F1 1
    assert abs(macro_f1(y, pred, 2) - (2 / 3 + 1) / 2) < 1e-9


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not _cuda_available(), reason="needs a GPU")),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "thinning", [None, {"mode": "crop", "p": 0.5, "min_points": 8}], ids=["base", "crop"]
)
def test_interrupted_training_resumes_to_the_same_result(tmp_path, monkeypatch, thinning, device):
    torch = pytest.importorskip("torch")
    from behavior.actions import train as tr

    if device == "cuda":  # same kernels in both runs, so the GPU comparison is meaningful
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
        monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    atol = 1e-6 if device == "cpu" else 1e-4
    write_synthetic_poses(tmp_path / "poses")
    cfg = tiny_cfg(tmp_path, POSE)
    c = yaml.safe_load(cfg.read_text())
    c["train"]["epochs"] = 4
    if thinning:  # thinning draws come from the per-sample generator: resumed runs match too
        c["data"]["augment"]["thinning"] = thinning
    cfg.write_text(yaml.safe_dump(c))
    full = tr.train(cfg, tmp_path / "poses", tmp_path / "full", seed=0, device=device)

    real_save = tr.save_last

    def crash_after_epoch_1(*a, **k):
        real_save(*a, **k)
        if a[5] == 1:  # epoch
            raise KeyboardInterrupt

    monkeypatch.setattr(tr, "save_last", crash_after_epoch_1)
    with pytest.raises(KeyboardInterrupt):
        tr.train(cfg, tmp_path / "poses", tmp_path / "cut", seed=0, device=device)
    monkeypatch.setattr(tr, "save_last", real_save)
    resumed = tr.train(cfg, tmp_path / "poses", tmp_path / "cut", seed=0, device=device)

    a, b = np.load(tmp_path / "full" / "val_probs.npz"), np.load(tmp_path / "cut" / "val_probs.npz")
    np.testing.assert_allclose(a["probs"], b["probs"], atol=atol)
    assert resumed["best_epoch"] == full["best_epoch"]
    log = (tmp_path / "cut" / "train_log.jsonl").read_text().splitlines()
    assert [json.loads(x)["epoch"] for x in log] == [0, 1, 2, 3]
    full_log = (tmp_path / "full" / "train_log.jsonl").read_text().splitlines()
    np.testing.assert_allclose(  # epochs 2-3 ran after the resume: same losses as uninterrupted
        [json.loads(x)["train_loss"] for x in log], [json.loads(x)["train_loss"] for x in full_log],
        rtol=atol,
    )  # fmt: skip

    c["train"]["lr"] = 0.5  # a changed config never resumes someone else's checkpoint
    cfg.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="different config"):
        tr.train(cfg, tmp_path / "poses", tmp_path / "cut", seed=0, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_restores_every_state_on_the_training_device(tmp_path, device):
    """save_last -> resume_state -> load: weights, optimizer, scheduler, epoch and every RNG
    (python, numpy, torch CPU, CUDA, loader) continue exactly, with tensors on `device`."""
    torch = pytest.importorskip("torch")
    import random

    from behavior.actions import train as tr

    def build():
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 3).to(device)
        o = torch.optim.AdamW(m.parameters(), lr=0.01)
        return m, o, torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=10)

    def step(m, o, s):
        x = torch.ones(2, 4, device=device)
        o.zero_grad()
        m(x).square().sum().backward()
        o.step()
        s.step()

    def draws(gen):
        out = [random.random(), float(np.random.rand()), torch.rand(1).item()]
        out += [torch.randint(0, 10**6, (1,), generator=gen).item()]
        if torch.cuda.is_available():
            out += [torch.rand(1, device="cuda").item()]
        return out

    model, opt, sched = build()
    gen = torch.Generator().manual_seed(5)
    for _ in range(3):
        step(model, opt, sched)
    cfg, fp = {"a": 1}, "fp"
    tr.save_last(tmp_path, model, opt, sched, gen, 7, 0.5, 6, 0, cfg, fp, None)
    expected = draws(gen)
    step(model, opt, sched)  # where the uninterrupted run goes next
    after_one_more = [p.detach().clone() for p in model.parameters()]

    tr.set_seed(123)  # a fresh process: different RNG states, fresh model and optimizer
    model2, opt2, sched2 = build()
    gen2 = torch.Generator().manual_seed(99)
    state = tr.resume_state(tmp_path, cfg, 0, fp, device)
    # the Kaggle failure: last.pt was mapped to "cuda", RNG states included. Loading never
    # depends on the training device (on a CPU-only machine this raised before the fix)
    for st in (state, tr.resume_state(tmp_path, cfg, 0, fp, "cuda")):
        assert st["rng"]["torch"].device.type == "cpu" and st["rng"]["loader"].device.type == "cpu"
        assert all(t.device.type == "cpu" for t in st["rng"]["cuda"])
    model2.load_state_dict(state["state_dict"])
    opt2.load_state_dict(state["optimizer"])
    sched2.load_state_dict(state["scheduler"])
    tr.restore_rng(state["rng"], gen2)
    assert (state["epoch"], state["best_f1"], state["best_epoch"]) == (7, 0.5, 6)
    assert draws(gen2) == expected
    assert sched2.last_epoch == 3 and sched2.get_last_lr() == pytest.approx(
        [0.01 * (1 + np.cos(np.pi * 3 / 10)) / 2]
    )
    for p in model2.parameters():
        assert p.device.type == device
        for k, v in opt2.state[p].items():
            if k != "step":  # Adam keeps its step counter on the CPU unless capturable
                assert v.device.type == device, k
    step(model2, opt2, sched2)
    for a, b in zip(after_one_more, model2.parameters(), strict=True):
        torch.testing.assert_close(a, b.detach())


def test_count_only_baseline_detects_a_duration_shortcut():
    from behavior.actions.metrics import count_only_baseline

    tr_n, tr_y = [7, 7, 7, 32, 32, 32], ["pick_up"] * 3 + ["carry"] * 3
    assert count_only_baseline(tr_n, tr_y, [7, 32], ["pick_up", "carry"]) == 1.0  # count = label
    same = count_only_baseline([8] * 6, tr_y, [8, 8], ["pick_up", "carry"])
    assert same == pytest.approx(1 / 3)  # no signal: one class always predicted (F1 2/3 and 0)


def test_probe_conditions_equalise_count_or_remove_motion():
    from behavior.actions.windows import PoseWindow

    pytest.importorskip("torch")
    from behavior.actions.window_study import intervene

    t = 10
    k = np.full((t, 17, 3), np.nan, np.float32)
    b = np.full((t, 4), np.nan, np.float32)
    for i in range(2, 9):  # 7 posed points, each with its own pose
        k[i], b[i] = i, (0, 0, 10, 100 + i)
    w = PoseWindow(k, b, np.full((t, 4), np.nan, np.float32))
    c = intervene(w, "central_k", 3)
    assert c.pose_frames() == 3 and np.flatnonzero(np.isfinite(c.kpts[:, 0, 0])).tolist() == [
        3,
        4,
        5,
    ]
    assert np.isnan(c.person_boxes[[2, 6, 7, 8]]).all()  # emptied like unboxed MEVA frames
    f = intervene(w, "freeze", 3)
    assert f.pose_frames() == 7  # count kept ...
    assert np.all(f.kpts[2:9] == 4) and np.all(f.person_boxes[2:9] == b[4])  # ... motion removed
    assert (
        intervene(w, "central_k", 8).pose_frames() == 7 and w.pose_frames() == 7
    )  # no-op, no mutation


def test_window_study_reports_every_condition_on_val(tmp_path):
    torch = pytest.importorskip("torch")
    from behavior.actions.dataset import PoseClips
    from behavior.actions.stgcn import build_model
    from behavior.actions.window_study import CONDITIONS, study, summary_rows

    write_synthetic_poses(tmp_path)
    classes = ["pick_up", "put_down"]
    dc = {**POSE["data"], "frames": 16}
    tr = PoseClips(tmp_path, "train", classes, dc, train=True)
    va = PoseClips(tmp_path, "val", classes, dc)
    torch.manual_seed(0)
    model = build_model({**POSE, "data": dc}, 2)
    r = study(model, tr, va, classes, "cpu", 8, k=8)
    assert set(r["conditions"]) == set(CONDITIONS) and r["n_val"] == len(va)
    for c in r["conditions"].values():
        cm = np.array(c["confusion_matrix"])
        assert cm.sum() + sum(c["abstained_per_class"].values()) == len(va)
        assert 0 <= c["count_rule_agreement"] <= 1
    assert set(r["coverage"]) == set(classes)
    rows = summary_rows({16: {0: r}})
    assert [x["condition"] for x in rows] == list(CONDITIONS)


def test_thinning_study_trains_baselines_and_variants_identically_and_reuses_runs(tmp_path):
    pytest.importorskip("torch")
    import json

    from behavior.actions.window_study import (
        CONDITIONS,
        STUDY_FILE,
        run_thinning_study,
        study_rows,
    )

    poses = tmp_path / "poses"
    write_synthetic_poses(poses, n_train=6)
    base = yaml.safe_load(tiny_cfg(tmp_path, POSE).read_text())
    base["train"]["epochs"] = 1
    cfg_path = tmp_path / "base.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    plan = {
        "base": {"sizes": [16], "thinning": None},
        "crop": {"sizes": [16], "thinning": {"mode": "crop", "p": 1.0, "min_points": 8}},
    }
    out = tmp_path / "runs"
    recs = run_thinning_study(str(cfg_path), str(poses), str(out), plan, seeds=[0], device="cpu")
    assert [(r["variant"], r["frames"]) for r in recs] == [("base", 16), ("crop", 16)]
    base_cfg = yaml.safe_load((out / "W16-s0" / "study_config.yaml").read_text())
    crop_cfg = yaml.safe_load((out / "W16-crop-s0" / "study_config.yaml").read_text())
    assert "thinning" not in base_cfg["data"]["augment"]
    assert crop_cfg["data"]["augment"].pop("thinning")["mode"] == "crop"
    assert crop_cfg == base_cfg  # only the thinning differs
    r = recs[1]["study"]
    assert set(r["conditions"]) == set(CONDITIONS) and r["thinning"]["mode"] == "crop"
    assert "real_full_windows" in r and "by_person_height" in r["conditions"]["pad_full"]
    assert len(study_rows(recs)) == 2 * len(CONDITIONS)
    stamp = (out / "W16-s0" / "metrics.json").stat().st_mtime
    again = run_thinning_study(str(cfg_path), str(poses), str(out), plan, seeds=[0], device="cpu")
    assert (out / "W16-s0" / "metrics.json").stat().st_mtime == stamp  # reused, not retrained
    assert json.loads((out / STUDY_FILE).read_text())[0]["seed"] == 0 and len(again) == 2
    (out / "W16-s0" / STUDY_FILE).unlink()  # re-study a finished run with a changed config
    changed = {
        **plan,
        "base": {"sizes": [16], "thinning": {"mode": "stride", "p": 1.0, "min_points": 8}},
    }
    with pytest.raises(ValueError, match="different config"):
        run_thinning_study(str(cfg_path), str(poses), str(out), changed, seeds=[0], device="cpu")


def test_preflight_checks_reproduce_seed0_baselines_and_gate_the_study(tmp_path):
    pytest.importorskip("torch")
    import json

    from behavior.actions.thinning_checks import approved_plan, run_checks
    from behavior.actions.window_study import run_study

    poses = tmp_path / "poses"
    write_synthetic_poses(poses, n_train=6)
    base = yaml.safe_load(tiny_cfg(tmp_path, POSE).read_text())
    base["train"]["epochs"] = 1
    cfg_path = tmp_path / "base.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    out = tmp_path / "runs"
    run_study(str(cfg_path), str(poses), str(out), sizes=[16], seeds=[0], device="cpu")
    (out / "pose_cache.json").write_text(json.dumps({"content_fingerprint": "abc"}))
    S = {
        "probe_points": 8,
        "screen": {"seed": 0, "tolerance": 0.01},
        "plan": {
            "base": {"sizes": [16], "thinning": None},
            "crop": {"sizes": [16], "thinning": {"mode": "crop", "p": 0.5, "min_points": 8}},
            "stride": {"sizes": [16], "thinning": {"mode": "stride", "p": 0.5, "min_points": 8}},
        },
    }
    r = run_checks(S, base, poses, out, {"content_fingerprint": "abc"}, "cpu")
    b = r["baselines"]["W16"]
    assert b["data"]["ok"] and b["rescored"]["ok"] and r["ok"]  # exact reproduction
    assert all(b["rescored"][c]["same_confusion"] for c in ("original", "central_k", "freeze"))
    assert "pad_full" in json.loads((out / "W16-s0" / "study_v2.json").read_text())["conditions"]
    d = r["variants"]["crop"]["W16"]["distortion"]
    assert set(d["classes"]) == {"pick_up", "put_down"} and "after" in d["classes"]["pick_up"]
    clean = {**r, "dirty": False}  # the test runs in a working tree with edits
    plan = approved_plan(S, clean, r["commit"])
    assert "base" in plan and set(plan) <= {"base", "crop", "stride"}
    with pytest.raises(RuntimeError, match="rerun"):
        approved_plan(S, clean, "other-commit")
    bad = run_checks(S, base, poses, out, {"content_fingerprint": "xyz"}, "cpu")
    assert not bad["ok"]
    with pytest.raises(RuntimeError, match="failed"):
        approved_plan(S, {**bad, "dirty": False}, bad["commit"])


def test_preflight_on_a_new_dataset_version_trains_fresh_baselines(tmp_path):
    pytest.importorskip("torch")
    import json

    from behavior.actions.thinning_checks import approved_plan, run_checks

    poses = tmp_path / "poses"
    write_synthetic_poses(poses, n_train=6)
    base = yaml.safe_load(tiny_cfg(tmp_path, POSE).read_text())
    out = tmp_path / "runs-v2"  # no study has run here: nothing to reproduce
    S = {
        "baselines": "fresh",
        "probe_points": 8,
        "screen": {"seed": 0, "tolerance": 0.01},
        "plan": {
            "base": {"sizes": [16], "thinning": None},
            "crop": {"sizes": [16], "thinning": {"mode": "crop", "p": 0.5, "min_points": 8}},
        },
    }
    r = run_checks(S, base, poses, out, {"content_fingerprint": "v2"}, "cpu")
    assert r["ok"] and r["baselines_mode"] == "fresh"
    assert r["baselines"]["W16"]["rescored"].startswith("not applicable")
    assert "screen" in r["variants"]["crop"]["W16"]
    assert json.loads((out / "pose_cache.json").read_text())["content_fingerprint"] == "v2"
    assert not list(out.glob("W16-s0"))  # no training in the pre-flight
    assert "base" in approved_plan(S, {**r, "dirty": False}, r["commit"])
    moved = run_checks(S, base, poses, out, {"content_fingerprint": "other"}, "cpu")
    assert not moved["ok"]  # the whole study must run on one pose copy
