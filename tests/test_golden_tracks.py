import json

import pytest
import yaml

from evaluation.team2 import golden_tracks as gt


def spec(tmp_path, det=b"det", reid=b"reid"):
    (tmp_path / "det.pth").write_bytes(det)
    (tmp_path / "reid.pth").write_bytes(reid)
    cfg = {
        "weights": {
            "detector": {"key": ["detector", "weights"], "sha256": gt.sha256(tmp_path / "det.pth")},
            "reid": {
                "key": ["tracking", "reid", "weights"],
                "sha256": gt.sha256(tmp_path / "reid.pth"),
            },
        },
        "sample_fps": 10,
        "min_frame_coverage": 0.98,
    }
    paths = {"detector": tmp_path / "det.pth", "reid": tmp_path / "reid.pth"}
    return cfg, paths


def test_weights_must_be_the_frozen_files(tmp_path):
    cfg, paths = spec(tmp_path)
    assert set(gt.check_weights(paths, cfg)) == {"detector", "reid"}
    (tmp_path / "det.pth").write_bytes(b"other")
    with pytest.raises(ValueError, match="not the frozen"):
        gt.check_weights(paths, cfg)
    with pytest.raises(FileNotFoundError, match="no fallback"):
        gt.check_weights({"detector": tmp_path / "missing.pth", "reid": paths["reid"]}, cfg)


def test_config_changes_only_the_weight_paths(tmp_path):
    cfg, paths = spec(tmp_path)
    (tmp_path / "configs").mkdir()
    base = {"sample_fps": 10, "detector": {"weights": "/Users/x/det.pth", "threshold": 0.2},
            "tracking": {"reid": {"weights": "/Users/x/reid.pth", "enabled": False}}}  # fmt: skip
    src = tmp_path / "configs" / "perception.yaml"
    src.write_text(yaml.safe_dump(base))
    cfg["perception_config_sha256"] = gt.sha256(src)
    new, diff = gt.frozen_config(tmp_path, paths, cfg)
    assert new["detector"] == {"weights": str(paths["detector"]), "threshold": 0.2}
    assert new["tracking"]["reid"] == {"weights": str(paths["reid"]), "enabled": False}
    assert [d["key"] for d in diff] == ["detector.weights", "tracking.reid.weights"]
    src.write_text(yaml.safe_dump({**base, "sample_fps": 5}))
    with pytest.raises(ValueError, match="not the frozen config"):
        gt.frozen_config(tmp_path, paths, cfg)


def frame(clip, i, tracks):
    return json.dumps({"video_id": clip, "frame": 3 * i, "t": round(i / 10, 3), "tracks": tracks})


def test_tracks_need_full_coverage_and_keypoints(tmp_path):
    clip = "2018-03-07.11-00-00.11-00-10.bus.G331"  # 10 s -> 100 frames expected
    person = {"track_id": 1, "cls": "person", "bbox": [0, 0, 10, 20], "score": 0.9,
              "kpts": [[1.0, 1.0, 0.9]] * 17}  # fmt: skip
    bag = {"track_id": 2, "cls": "backpack", "bbox": [0, 0, 5, 5], "score": 0.8}
    p = tmp_path / "tracks.jsonl"
    p.write_text("\n".join(frame(clip, i, [person, bag]) for i in range(100)) + "\n")
    c = gt.check_tracks(p, clip, {"sample_fps": 10, "min_frame_coverage": 0.98})
    assert (c["frames"], c["person_ids"], c["object_ids"], c["max_gap_s"]) == (100, 1, 1, 0.1)
    p.write_text("\n".join(frame(clip, i, [person]) for i in range(50)) + "\n")
    with pytest.raises(ValueError, match="frames"):
        gt.check_tracks(p, clip, {"sample_fps": 10, "min_frame_coverage": 0.98})
    no_kpts = {k: v for k, v in person.items() if k != "kpts"}
    p.write_text("\n".join(frame(clip, i, [no_kpts]) for i in range(100)) + "\n")
    with pytest.raises(ValueError, match="without keypoints"):
        gt.check_tracks(p, clip, {"sample_fps": 10, "min_frame_coverage": 0.98})


def test_clip_length_comes_from_the_name():
    assert gt.clip_seconds("2018-03-07.11-00-00.11-05-00.bus.G331") == 300.0


def test_delivered_tracks_need_the_frozen_weights(tmp_path):
    cfg, _ = spec(tmp_path)
    cfg.update(team1_commit="133f92b", perception_config_sha256="c" * 64)
    clip = "2018-03-07.11-00-00.11-00-10.bus.G331"
    person = {"track_id": 1, "cls": "person", "bbox": [0, 0, 10, 20], "score": 0.9,
              "kpts": [[1.0, 1.0, 0.9]] * 17}  # fmt: skip
    d = tmp_path / "delivered"
    (d / clip).mkdir(parents=True)
    (d / clip / "tracks.jsonl").write_text("\n".join(frame(clip, i, [person]) for i in range(100)))
    setup = {"git_commit": "133f92b", "perception_config_sha256": "d" * 64, "sample_fps": 10,
             "detector": {"sha256": cfg["weights"]["detector"]["sha256"]},
             "reid": {"sha256": cfg["weights"]["reid"]["sha256"]}}  # fmt: skip
    (d / "run.json").write_text(json.dumps({"setup": setup}))
    rec = gt.verify_delivered(d, [clip], cfg)
    assert rec["same_commit_as_frozen_val_run"] and not rec["same_config_as_frozen_val_run"]
    assert rec["clips"][clip]["checks"]["frames"] == 100
    with pytest.raises(ValueError, match="no tracks.jsonl"):
        gt.verify_delivered(d, [clip, "2018-03-07.11-00-00.11-00-10.bus.G332"], cfg)
    setup["detector"]["sha256"] = "0" * 64
    (d / "run.json").write_text(json.dumps({"setup": setup}))
    with pytest.raises(ValueError, match="not the frozen run"):
        gt.verify_delivered(d, [clip], cfg)
