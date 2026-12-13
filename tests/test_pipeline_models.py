"""Which trained weights the end-to-end pipeline uses: config, then environment, then the default.

No model is loaded: only the choice and what run.json records about it."""

import copy
import hashlib

import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from perception.reid.dinov2 import reid_weights  # noqa: E402
from perception.run import DEFAULT_CONFIG  # noqa: E402
from serving.pipeline.run import resolve_models  # noqa: E402

ENV = ("FACEBLIND_DETECTOR_WEIGHTS", "FACEBLIND_REID_WEIGHTS", "FACEBLIND_OWNERSHIP_MODEL",
       "FACEBLIND_ACTIONS_MODEL")  # fmt: skip


@pytest.fixture
def cfg(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return copy.deepcopy(yaml.safe_load(DEFAULT_CONFIG.read_text()))


def weights_file(tmp_path, name, content=b"weights"):
    path = tmp_path / name
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def test_defaults_are_recorded_as_defaults(cfg):
    models, own_args, actions = resolve_models(cfg, "rules", None)
    assert models["detector"] == {"file": None, "default": "COCO-pretrained RF-DETR medium"}
    assert models["reid"] == {"file": None, "default": "frozen dinov2_vits14"}  # stitching is on
    assert models["ownership"] == {"file": None, "default": "rules"}
    assert models["actions"] == {"file": None, "default": "none"}
    assert own_args["ownership_model"] == "rules" and actions is None


def test_environment_fills_empty_config_and_is_hashed(cfg, tmp_path, monkeypatch):
    det, det_sha = weights_file(tmp_path, "detector.pth", b"det")
    reid, reid_sha = weights_file(tmp_path, "reid.pth", b"reid")
    monkeypatch.setenv("FACEBLIND_DETECTOR_WEIGHTS", str(det))
    monkeypatch.setenv("FACEBLIND_REID_WEIGHTS", str(reid))
    models, _, _ = resolve_models(cfg, "rules", None)
    assert cfg["detector"]["weights"] == str(det)  # perception.run reads the filled config
    assert cfg["tracking"]["reid"]["weights"] == str(reid)
    assert models["detector"] == {"file": str(det), "sha256": det_sha}
    assert models["reid"] == {"file": str(reid), "sha256": reid_sha}


def test_config_beats_environment(cfg, tmp_path, monkeypatch):
    mine, _ = weights_file(tmp_path, "mine.pth")
    monkeypatch.setenv("FACEBLIND_DETECTOR_WEIGHTS", str(tmp_path / "server.pth"))
    cfg["detector"]["weights"] = str(mine)
    models, _, _ = resolve_models(cfg, "rules", None)
    assert models["detector"]["file"] == str(mine)


def test_environment_ownership_model_keeps_pipeline_settings(cfg, tmp_path, monkeypatch):
    model, sha = weights_file(tmp_path, "ownership.pt")
    monkeypatch.setenv("FACEBLIND_OWNERSHIP_MODEL", str(model))
    models, own_args, _ = resolve_models(cfg, None, None)
    pipeline = yaml.safe_load((DEFAULT_CONFIG.parent / "ownership" / "pipeline.yaml").read_text())
    assert own_args == {"ownership_model": model, "ownership_threshold": pipeline["min_prob"],
                        "ownership_switch_hold_s": pipeline["switch_hold_s"]}  # fmt: skip
    assert models["ownership"]["sha256"] == sha
    assert models["ownership"]["min_prob"] == pipeline["min_prob"]


def test_missing_ownership_checkpoint_falls_back_to_rules_visibly(cfg, tmp_path):
    pipeline = tmp_path / "pipeline.yaml"
    pipeline.write_text(f"model: {tmp_path / 'missing.pt'}\nmin_prob: 0.3\nswitch_hold_s: 0.5\n")
    import serving.pipeline.run as pipeline_run

    with pytest.MonkeyPatch.context() as mp:
        real = pipeline_run.ownership_choice
        mp.setattr(pipeline_run, "ownership_choice",
                   lambda m, p, h: real(m, p, h, pipeline_cfg=pipeline))  # fmt: skip
        with pytest.warns(UserWarning, match="using the rules"):
            models, own_args, _ = pipeline_run.resolve_models(cfg, None, None)
    assert models["ownership"] == {"file": None, "default": "rules"}  # run.json shows the fallback
    assert own_args["ownership_model"] == "rules"


def test_reid_weights_from_environment(monkeypatch):
    monkeypatch.delenv("FACEBLIND_REID_WEIGHTS", raising=False)
    assert reid_weights({"weights": None}) is None
    monkeypatch.setenv("FACEBLIND_REID_WEIGHTS", "/models/reid.pth")
    assert reid_weights({"weights": None}) == "/models/reid.pth"
    assert reid_weights({"weights": "/mine.pth"}) == "/mine.pth"


def fake_perception(video, out, cfg, video_id):
    from contracts.schemas import TracksFrame

    out.parent.mkdir(parents=True, exist_ok=True)
    rec = TracksFrame(video_id=video_id, frame=0, t=0.0, tracks=[])
    out.write_text(rec.model_dump_json() + "\n")
    fake_perception.calls.append(video_id)
    return 1


def test_tracks_batch_layout_resume_and_frozen_setup(cfg, tmp_path, monkeypatch):
    import serving.pipeline.tracks_batch as tb

    fake_perception.calls = []
    monkeypatch.setattr(tb, "run_perception", fake_perception)
    videos = [tmp_path / "2018-03-15.15-40-01.15-45-01.school.G328.r13.avi"]
    root = tmp_path / "tracks" / "20261212-abc1234"
    record = tb.run_batch(videos, root, "val")
    clip = "2018-03-15.15-40-01.15-45-01.school.G328"
    assert (root / "val" / clip / "tracks.jsonl").exists()
    assert clip in record["clips"]["val/" + clip]["video"]
    assert record["setup"]["detector"]["default"].startswith("COCO")

    tb.run_batch(videos, root, "val")  # resumed: valid file is kept
    assert fake_perception.calls == [clip]

    det, _ = weights_file(tmp_path, "detector.pth")
    monkeypatch.setenv("FACEBLIND_DETECTOR_WEIGHTS", str(det))
    with pytest.raises(SystemExit, match="detector"):  # golden must use the same detector as val
        tb.run_batch(videos, root, "golden")
