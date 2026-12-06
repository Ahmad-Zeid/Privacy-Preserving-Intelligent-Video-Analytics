"""Re-ID (P4): fine-tuning DINOv2 on MEVID. CPU only; a tiny fake ViT replaces DINOv2."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
yaml = pytest.importorskip("yaml")

from perception.reid.dinov2 import DINOv2Embedder, DINOv2ReID  # noqa: E402

CONFIG = Path("configs/reid/dinov2_vits14_mevid_blur.yaml")


class FakeViT(torch.nn.Module):
    """Same shape as a torch.hub DINOv2: `blocks`, `norm`, `embed_dim`; images -> (B, embed_dim)."""

    embed_dim = 8

    def __init__(self, depth=6):
        super().__init__()
        self.stem = torch.nn.Linear(3, self.embed_dim)
        self.blocks = torch.nn.ModuleList(
            torch.nn.Linear(self.embed_dim, self.embed_dim) for _ in range(depth)
        )
        self.norm = torch.nn.LayerNorm(self.embed_dim)

    def forward(self, x):
        x = self.stem(x.mean(dim=(2, 3)))
        for b in self.blocks:
            x = x + b(x)
        return self.norm(x)


def trainable(module):
    return all(p.requires_grad for p in module.parameters())


def frozen(module):
    return not any(p.requires_grad for p in module.parameters())


def test_only_the_last_blocks_and_final_norm_are_trained():
    vit = FakeViT(depth=6)
    DINOv2ReID(vit, train_last_blocks=2)
    assert frozen(vit.stem)
    assert all(frozen(b) for b in vit.blocks[:4])
    assert all(trainable(b) for b in vit.blocks[4:])
    assert trainable(vit.norm)


def test_zero_trained_blocks_freezes_the_whole_backbone():
    vit = FakeViT()
    DINOv2ReID(vit, train_last_blocks=0)
    assert frozen(vit)


def test_train_last_blocks_must_fit_the_model():
    with pytest.raises(ValueError, match="between 0 and 6"):
        DINOv2ReID(FakeViT(depth=6), train_last_blocks=7)


def test_train_mode_gives_logits_and_features_eval_mode_features_only():
    model = DINOv2ReID(FakeViT(), train_last_blocks=2)
    model.classifier = torch.nn.Linear(model.feature_dim, 5)
    x = torch.randn(3, 3, 28, 14)
    logits, feats = model.train()(x)
    assert logits.shape == (3, 5) and feats.shape == (3, 8)
    assert model.eval()(x).shape == (3, 8)


def test_classifier_learns_faster_than_pretrained_blocks():
    model = DINOv2ReID(FakeViT(), train_last_blocks=2)
    model.classifier = torch.nn.Linear(model.feature_dim, 5)
    head, body = model.param_groups({"lr": 1e-5, "classifier_lr_mult": 10})
    assert head["lr"] == pytest.approx(1e-4) and body["lr"] == pytest.approx(1e-5)
    assert {id(p) for p in head["params"]} == {id(p) for p in model.classifier.parameters()}
    # frozen parameters are not handed to the optimiser
    assert all(p.requires_grad for p in body["params"])
    # two Linear blocks (weight, bias) + final norm (weight, bias)
    assert len(body["params"]) == 2 * 2 + 2


def test_fine_tuned_model_works_as_an_embedder():
    model = DINOv2ReID(FakeViT(), train_last_blocks=2)
    crops = [np.full((80, 40, 3), v, np.uint8) for v in (10, 200)]
    out = DINOv2Embedder(model=model, device="cpu", image_size=(28, 14)).embed(crops)
    assert out.shape == (2, 8)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def _fake_mevid(root, n_train_ids=4):
    """Train: n ids x 2 tracklets x 4 frames. Test: person 99, query on camera 330; gallery on
    camera 424 in the same outfit and in a changed one."""
    names, info, start = [], [], 0
    for pid in range(1, n_train_ids + 1):
        for t, cam in enumerate((330, 424)):
            frames = [f"{pid:04d}O001C{cam}T{t:03d}F{i:05d}.jpg" for i in range(4)]
            names += frames
            info.append(f"{start} {start + 3} {pid} 1 {cam}")
            start += 4
            d = root / "bbox_train" / f"{pid:04d}"
            d.mkdir(parents=True, exist_ok=True)
            for i, n in enumerate(frames):  # each person gets their own colour
                cv2.imwrite(str(d / n), np.full((64, 32, 3), 50 * pid + i, np.uint8))
    (root / "train_name.txt").write_text("\n".join(names))
    (root / "track_train_info.txt").write_text("\n".join(info) + "\n")

    test = [f"0099O001C330T000F{i:05d}.jpg" for i in range(2)]
    test += [f"0099O001C424T001F{i:05d}.jpg" for i in range(2)]
    test += [f"0099O002C424T002F{i:05d}.jpg" for i in range(2)]  # changed outfit
    (root / "test_name.txt").write_text("\n".join(test))
    (root / "track_test_info.txt").write_text("0 1 99 1 330\n2 3 99 1 424\n4 5 99 2 424\n")
    (root / "query_IDX.txt").write_text("0\n")
    (root / "bbox_test" / "0099").mkdir(parents=True)
    for n in test:
        cv2.imwrite(str(root / "bbox_test" / "0099" / n), np.full((64, 32, 3), 90, np.uint8))


def _tiny_config(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["data"] |= {"image_size": [28, 14], "num_workers": 0}
    cfg["train"] |= {"epochs": 1, "ids_per_batch": 2, "imgs_per_id": 2, "train_last_blocks": 2}
    cfg["train"] |= {"warmup_epochs": 1, "eval_every": 0}
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_run_trains_only_the_chosen_blocks_and_writes_results(tmp_path):
    from perception.reid.train_dinov2 import run

    data = tmp_path / "mevid"
    data.mkdir()
    _fake_mevid(data)
    vit = FakeViT(depth=6)
    before = {k: v.clone() for k, v in vit.state_dict().items()}

    result = run(_tiny_config(tmp_path), data, tmp_path / "out", seed=0, backbone=vit)

    after = vit.state_dict()
    assert torch.equal(before["stem.weight"], after["stem.weight"])  # frozen: untouched
    assert torch.equal(before["blocks.0.weight"], after["blocks.0.weight"])
    assert not torch.equal(before["blocks.5.weight"], after["blocks.5.weight"])  # trained
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["scores"] == result["scores"]
    assert set(saved["scores"]) == {"standard", "same_outfit", "changed_outfit"}
    assert len(saved["train_history"]) == 1
    assert saved["trainable_params"] == 2 * (8 * 8 + 8) + 2 * 8
    assert (tmp_path / "out" / "model.pth").exists()
    assert (tmp_path / "out" / "checkpoint.pth").exists()


def test_osnet_still_trains_everything_at_one_learning_rate():
    """The per-part learning rate hook is opt-in: OSNet has no `param_groups`."""
    from perception.reid.osnet import build_osnet

    assert not hasattr(build_osnet("osnet_x0_25"), "param_groups")
