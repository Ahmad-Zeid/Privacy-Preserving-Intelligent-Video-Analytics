"""Re-ID (P3): MEVID index, scoring and OSNet. CPU only, tiny synthetic data, no downloads."""

from pathlib import Path

import numpy as np
import pytest

from evaluation.team1.reid_metrics import cosine_distmat, evaluate
from perception.reid.mevid import load_mevid, subsample_frames


# ------------------------------------------------------------------ scoring
def test_perfect_ranking_scores_one():
    # 2 queries, 4 gallery items; each query's true match (other camera) is closest.
    q_pids, g_pids = np.array([1, 2]), np.array([1, 2, 3, 4])
    q_cams, g_cams = np.array([10, 10]), np.array([20, 20, 20, 20])
    dist = np.array([[0.1, 0.9, 0.8, 0.7], [0.9, 0.1, 0.8, 0.7]])
    r = evaluate(dist, q_pids, g_pids, q_cams, g_cams)
    assert r["mAP"] == pytest.approx(1.0) and r["rank1"] == pytest.approx(1.0)


def test_known_average_precision():
    # Correct matches at ranks 2 and 4 -> AP = (1/2 + 2/4) / 2 = 0.5, rank-1 miss, rank-5 hit.
    dist = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    g_pids = np.array([9, 1, 8, 1, 7])
    r = evaluate(dist, np.array([1]), g_pids, np.array([0]), np.full(5, 5))
    assert r["mAP"] == pytest.approx(0.5)
    assert r["rank1"] == 0.0 and r["rank5"] == 1.0


def test_same_camera_matches_are_ignored():
    # The closest item is the same person on the SAME camera: junk, not a hit and not a miss.
    dist = np.array([[0.0, 0.5, 0.6]])
    r = evaluate(dist, np.array([1]), np.array([1, 1, 2]), np.array([3]), np.array([3, 4, 4]))
    assert r["rank1"] == 1.0 and r["mAP"] == pytest.approx(1.0)


def test_outfit_modes_split_the_matches():
    # Gallery: same person in the same outfit (rank 1) and in a changed outfit (rank 3).
    dist = np.array([[0.1, 0.2, 0.3]])
    g_pids, g_out = np.array([1, 2, 1]), np.array([5, 0, 6])
    args = (np.array([1]), g_pids, np.array([0]), np.array([1, 1, 1]), np.array([5]), g_out)
    assert evaluate(dist, *args, mode="same_outfit")["rank1"] == 1.0
    changed = evaluate(dist, *args, mode="changed_outfit")
    # The same-outfit match becomes junk, so the changed-outfit one is at rank 2.
    assert changed["rank1"] == 0.0 and changed["mAP"] == pytest.approx(0.5)


def test_queries_without_any_match_are_skipped():
    dist = np.array([[0.1, 0.2], [0.3, 0.4]])
    r = evaluate(dist, np.array([1, 7]), np.array([1, 2]), np.array([0, 0]), np.array([1, 1]))
    assert r["num_valid_queries"] == 1.0


def test_cosine_distmat_is_zero_for_same_direction():
    d = cosine_distmat(np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([[3.0, 0.0]]))
    assert d[0, 0] == pytest.approx(0.0) and d[1, 0] == pytest.approx(1.0)


# ------------------------------------------------------------------ MEVID index
def _fake_mevid(root: Path) -> None:
    """3 tracklets: train (person 1); test query and gallery (person 2, cams 330 and 424)."""
    (root / "train_name.txt").write_text(
        "\n".join(f"0001O001C330T000F{i:05d}.jpg" for i in range(4))
    )
    (root / "track_train_info.txt").write_text("0 3 1 1 330\n")
    test = [f"0002O001C330T000F{i:05d}.jpg" for i in range(3)]
    test += [f"0002O002C424T001F{i:05d}.jpg" for i in range(2)]
    (root / "test_name.txt").write_text("\n".join(test))
    (root / "track_test_info.txt").write_text("0 2 2 1 330\n3 4 2 2 424\n")
    (root / "query_IDX.txt").write_text("0\n")


def test_load_mevid_splits_and_paths(tmp_path):
    _fake_mevid(tmp_path)
    split = load_mevid(tmp_path)
    assert [len(x) for x in (split.train, split.query, split.gallery)] == [1, 1, 1]
    q, g = split.query[0], split.gallery[0]
    assert (q.pid, q.outfit, q.camid, len(q.img_paths)) == (2, 1, 330, 3)
    assert (g.pid, g.outfit, g.camid, len(g.img_paths)) == (2, 2, 424, 2)
    assert split.train[0].img_paths[0] == tmp_path / "bbox_train/0001/0001O001C330T000F00000.jpg"
    assert split.summary()["train"] == {"ids": 1, "outfits": 1, "tracklets": 1, "images": 4}


def test_load_mevid_reads_float_formatted_tables(tmp_path):
    # The real MEVID files store integers as floats, e.g. "0.000000000000000000e+00".
    _fake_mevid(tmp_path)
    for name in ("track_train_info.txt", "track_test_info.txt", "query_IDX.txt"):
        f = tmp_path / name
        rows = [[int(v) for v in ln.split()] for ln in f.read_text().splitlines() if ln.strip()]
        np.savetxt(f, np.array(rows, dtype=float))
    split = load_mevid(tmp_path)
    assert (split.query[0].pid, split.query[0].camid, len(split.query[0].img_paths)) == (2, 330, 3)
    assert (split.gallery[0].outfit, split.gallery[0].camid) == (2, 424)


def test_load_mevid_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="query_IDX.txt"):
        load_mevid(tmp_path)


def test_subsample_frames():
    assert subsample_frames(3, 8).tolist() == [0, 1, 2]
    idx = subsample_frames(100, 4)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 4


# ------------------------------------------------------------------ head blur on crops (needs cv2)
def test_crop_head_blur_only_touches_the_top():
    pytest.importorskip("cv2")
    from perception.privacy.head_blur import blur_crop_head

    rng = np.random.default_rng(0)
    crop = rng.integers(0, 255, (128, 64, 3), dtype=np.uint8)
    out = blur_crop_head(crop, 0.25, {"pixelate_blocks": 4, "gaussian_sigma": 6})
    assert not np.array_equal(out[:32], crop[:32])  # head area changed
    assert np.array_equal(out[32:], crop[32:])  # body untouched
    assert out[:32].std() < crop[:32].std() / 3  # and its detail is destroyed


# ------------------------------------------------------------------ OSNet (needs torch)
def test_osnet_embeddings_shape_and_norm():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from perception.reid.embedder import OSNetEmbedder
    from perception.reid.osnet import build_osnet

    emb = OSNetEmbedder(model=build_osnet("osnet_x0_25"), image_size=(64, 32), device="cpu")
    crops = [np.full((120, 50, 3), v, np.uint8) for v in (0, 128, 255)]
    f = emb.embed(crops)
    assert f.shape == (3, 512)
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0, atol=1e-5)
    assert emb.embed([]).shape == (0, 512)


def test_pk_sampler_covers_every_image_once_per_epoch():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    import random

    from perception.reid.train_osnet import PKSampler

    random.seed(0)
    labels = [lab for lab in range(10) for _ in range(20)]  # 10 people x 20 images
    order = list(PKSampler(labels, p=2, k=4))
    # every image at most once; only the last few chunks can be left over (< P people remain)
    assert len(order) == len(set(order)) and len(order) >= 200 - 20
    for b in range(0, len(order), 8):  # every batch: 2 people x 4 images
        batch = [labels[i] for i in order[b : b + 8]]
        assert sorted({lab: batch.count(lab) for lab in batch}.values()) == [4, 4]


def test_lr_warms_up_then_decays_to_zero():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from perception.reid.train_osnet import lr_factor

    f = [lr_factor(e, warmup=2, total=12) for e in range(12)]
    assert f[0] == pytest.approx(0.5) and f[1] == pytest.approx(1.0) and f[2] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[1:], f[2:], strict=False)) and f[-1] < 0.05
