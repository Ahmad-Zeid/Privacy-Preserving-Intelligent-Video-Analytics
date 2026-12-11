"""Check real tensor alignment against RF-DETR's custom-class inference convention."""

from types import SimpleNamespace

import pytest

from perception.detector.coco_start import coco_rows, coco_start_weights


def test_initialization_matches_zero_based_rfdetr_slots_and_rebuilds_legacy_cache(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("rfdetr")
    from rfdetr.utilities.class_names import prediction_labels

    names = ["person", "backpack", "handbag", "suitcase"]
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    rows = coco_rows(categories, {})
    assert rows == [1, 27, 31, 33, 0]
    model = SimpleNamespace(
        class_names=names,
        model=SimpleNamespace(args=SimpleNamespace(num_classes=4)),
        model_config=SimpleNamespace(num_keypoints_per_class=[]),
    )
    assert prediction_labels(model).class_id_to_name == dict(enumerate(names))
    original = torch.arange(91 * 2).reshape(91, 2).float()
    state = {
        "class_embed.weight": original,
        "class_embed.bias": original[:, 0],
        "transformer.enc_out_class_embed.0.weight": original + 1000,
        "backbone.weight": torch.ones(2, 2),
    }
    source, out = tmp_path / "coco.pth", tmp_path / "start.pth"
    torch.save({"model": state, "optimizer": {}, "lr_scheduler": {}}, source)
    torch.save({"model": {"class_embed.weight": original[[0, 1, 27, 31, 33]]}}, out)
    coco_start_weights(source, categories, {}, out)
    fixed = torch.load(out, weights_only=False)
    assert torch.equal(fixed["model"]["class_embed.weight"], original[rows])
    assert torch.equal(
        fixed["model"]["transformer.enc_out_class_embed.0.weight"], (original + 1000)[rows]
    )
    assert torch.equal(fixed["model"]["backbone.weight"], state["backbone.weight"])
    assert "optimizer" not in fixed and "lr_scheduler" not in fixed
    assert fixed["faceblind_coco_start"]["version"] == 2
    timestamp = out.stat().st_mtime_ns
    coco_start_weights(source, categories, {}, out)
    assert out.stat().st_mtime_ns == timestamp
