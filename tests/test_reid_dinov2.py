"""Re-ID (P4): DINOv2 embedder. CPU only; a tiny fake backbone replaces DINOv2 (no download)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from perception.reid.dinov2 import DINOv2Embedder  # noqa: E402


class FakeDINOv2(torch.nn.Module):
    """Same contract as DINOv2: image batch (B, 3, H, W) -> CLS vector (B, embed_dim)."""

    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.seen_shapes = []
        self.proj = torch.nn.Linear(3, self.embed_dim)

    def forward(self, x):
        self.seen_shapes.append(tuple(x.shape))
        return self.proj(x.mean(dim=(2, 3)))  # average colour -> vector


def crops(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (rng.integers(40, 200), 60, 3), dtype=np.uint8) for _ in range(n)]


def test_embeddings_have_one_row_per_crop_and_unit_length():
    emb = DINOv2Embedder(model=FakeDINOv2(), device="cpu", batch_size=4)
    out = emb.embed(crops(10))
    assert out.shape == (10, 8) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def test_crops_are_resized_and_batched():
    model = FakeDINOv2()
    DINOv2Embedder(model=model, device="cpu", batch_size=4, image_size=(28, 14)).embed(crops(10))
    assert model.seen_shapes == [(4, 3, 28, 14), (4, 3, 28, 14), (2, 3, 28, 14)]


def test_no_crops_gives_empty_array():
    out = DINOv2Embedder(model=FakeDINOv2(), device="cpu").embed([])
    assert out.shape == (0, 8)


def test_image_size_must_be_a_multiple_of_the_patch_size():
    with pytest.raises(ValueError, match="multiples of 14"):
        DINOv2Embedder(model=FakeDINOv2(), device="cpu", image_size=(256, 128))


def _fake_mevid_with_images(root):
    """Person 2: query on camera 330; gallery on camera 424, same outfit and a changed outfit."""
    import cv2

    (root / "train_name.txt").write_text("0001O001C330T000F00000.jpg")
    (root / "track_train_info.txt").write_text("0 0 1 1 330\n")
    names = [f"0002O001C330T000F{i:05d}.jpg" for i in range(3)]
    names += [f"0002O001C424T001F{i:05d}.jpg" for i in range(2)]
    names += [f"0002O002C424T002F{i:05d}.jpg" for i in range(2)]
    (root / "test_name.txt").write_text("\n".join(names))
    (root / "track_test_info.txt").write_text("0 2 2 1 330\n3 4 2 1 424\n5 6 2 2 424\n")
    (root / "query_IDX.txt").write_text("0\n")
    (root / "bbox_test" / "0002").mkdir(parents=True)
    for i, n in enumerate(names):
        cv2.imwrite(str(root / "bbox_test" / "0002" / n), np.full((128, 64, 3), 40 * i, np.uint8))


def test_eval_dinov2_writes_metrics_for_every_mode(tmp_path):
    from perception.reid.eval_dinov2 import run

    data = tmp_path / "mevid"
    data.mkdir()
    _fake_mevid_with_images(data)
    config = "configs/reid/dinov2_vits14_frozen_blur.yaml"
    result = run(Path(config), data, tmp_path / "out", seed=0, model=FakeDINOv2())
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["scores"] == result["scores"]
    assert set(saved["scores"]) == {"standard", "same_outfit", "changed_outfit"}
    # the gallery holds only true matches, so every mode scores perfectly
    assert all(s["mAP"] == pytest.approx(1.0) for s in saved["scores"].values())


def test_load_finetuned_keeps_only_the_backbone(tmp_path):
    from perception.reid.dinov2 import load_finetuned

    trained = FakeDINOv2()
    state = {f"backbone.{k}": v for k, v in trained.state_dict().items()}
    state["classifier.weight"] = torch.zeros(104, 8)  # training-only head: must be dropped
    torch.save(state, tmp_path / "model.pth")

    model = load_finetuned(tmp_path / "model.pth", backbone=FakeDINOv2())
    for k, v in trained.state_dict().items():
        assert torch.equal(model.state_dict()[k], v)


def test_load_finetuned_rejects_a_file_without_backbone_tensors(tmp_path):
    from perception.reid.dinov2 import load_finetuned

    torch.save(FakeDINOv2().state_dict(), tmp_path / "model.pth")  # no "backbone." prefix
    with pytest.raises(ValueError, match="not a train_dinov2.py model.pth"):
        load_finetuned(tmp_path / "model.pth", backbone=FakeDINOv2())
