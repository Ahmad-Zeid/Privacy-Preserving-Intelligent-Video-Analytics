"""Owner agreement on MEVA-style pairs, and the evaluation runner on tiny inputs."""

import json

import pytest

from contracts.schemas import ObjectOwnership, OwnershipFrame
from evaluation.team2 import ownership_eval


def own(t, obj, owner, video="v"):
    o = ObjectOwnership(
        object_track_id=obj, owner_track_id=owner, owner_score=1.0, state="attended"
    )
    return OwnershipFrame(video_id=video, t=t, objects=[o])


def pair(act, label, person, obj, t0, t1, distractors=(), video="v", object_type="bag"):
    return {
        "video_id": video, "act_id": act, "label": label, "person_id": person, "object_id": obj,
        "object_type": object_type, "t_start": t0, "t_end": t1, "distractors": list(distractors),
    }  # fmt: skip


def test_agreement_at_the_end_of_each_activity():
    pred = {"v": [own(0.0, 10, None), own(2.0, 10, 1), own(5.0, 10, 3), own(8.0, 11, None)]}
    pairs = [
        pair(1, "pick_up", 1, 10, 0.0, 2.0, distractors=[3]),  # owner 1 at t=2: agree
        pair(2, "put_down", 1, 10, 3.0, 5.0, distractors=[3]),  # owner 3 at t=5: disagree
        pair(3, "transfer", 1, 11, 6.0, 8.0),  # no owner for 11
        pair(3, "transfer", 2, 11, 6.0, 8.0),  # same activity, second party
    ]
    m = ownership_eval.pair_agreement(pred, pairs, max_offset_s=0.5)
    assert m["n"] == 3 and m["agreement"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["no_owner"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["per_label"]["transfer"] == {
        "agreement": 0.0, "no_owner": 1.0, "n": 1, "chance": 1.0
    }  # fmt: skip
    assert m["chance"] == pytest.approx(
        (0.5 + 0.5 + 1.0) / 3, abs=1e-3
    )  # transfer: both people are its own


def test_either_transfer_party_agrees_and_far_frames_do_not_count():
    pairs = [pair(1, "transfer", 1, 10, 0.0, 4.0), pair(1, "transfer", 2, 10, 0.0, 4.0)]
    assert ownership_eval.pair_agreement({"v": [own(4.1, 10, 2)]}, pairs, 0.5)["agreement"] == 1.0
    far = ownership_eval.pair_agreement({"v": [own(6.0, 10, 2)]}, pairs, 0.5)
    assert far["agreement"] == 0.0 and far["no_owner"] == 1.0


def test_runner_scores_a_tiny_meva_folder_and_refuses_test(tmp_path, monkeypatch):
    from behavior.ownership.synthetic import generate_scene, load_config

    scene = generate_scene(5, 0, *load_config(), stories=["drop_stay"], n_bystanders=0)
    d = tmp_path / "val"
    (d / scene.video_id).mkdir(parents=True)
    (d / scene.video_id / "tracks.jsonl").write_text(
        "".join(fr.model_dump_json() + "\n" for fr in scene.tracks)
    )
    owner_frames = [
        fr for fr in scene.ownership if fr.objects and fr.objects[0].owner_track_id is not None
    ]
    last = owner_frames[-1]
    rows = [pair(1, "carry", last.objects[0].owner_track_id, last.objects[0].object_track_id,
                 0.0, last.t, video=scene.video_id)]  # fmt: skip
    (d / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "summary.json").write_text(json.dumps({"split": "val"}))
    cfg = {"max_offset_s": 0.5, "meva": {"at": "end"}}
    m = ownership_eval.eval_meva(ownership_eval.load_model("rules"), d, cfg)[None]
    assert m["n"] == 1 and m["agreement"] == 1.0  # rules: the bag is still its owner's

    (d / "summary.json").write_text(json.dumps({"split": "test"}))
    with pytest.raises(SystemExit):
        ownership_eval.eval_meva(ownership_eval.load_model("rules"), d, cfg)


def test_synthetic_eval_returns_owner_scores():
    cfg = {"max_offset_s": 0.5, "synthetic": {"val_seed": 1, "val_n": 2}}
    m = ownership_eval.eval_synthetic(ownership_eval.load_model("nearest"), cfg)[None]
    assert m["n_scenes"] == 2 and 0.0 <= m["owner_accuracy"] <= 1.0
    assert "stretches" not in m


def test_an_object_track_that_ends_early_is_scored_at_its_last_frame_in_the_activity():
    # MEVA: the object is boxed only part of the activity; frames after it don't contain it
    pred = {
        "v": [own(1.0, 10, 1), own(1.5, 10, 1), OwnershipFrame(video_id="v", t=3.0, objects=[])]
    }
    m = ownership_eval.pair_agreement(pred, [pair(1, "put_down", 1, 10, 0.0, 3.0)], 0.5)
    assert m["agreement"] == 1.0 and m["no_owner"] == 0.0


def test_agreement_is_split_by_object_type():
    pred = {"v": [own(2.0, 10, 1), own(2.0, 11, 3)]}
    pairs = [
        pair(1, "carry", 1, 10, 0.0, 2.0, distractors=[3]),  # bag, agrees
        pair(2, "carry", 1, 11, 0.0, 2.0, distractors=[3], object_type="other"),  # disagrees
    ]
    m = ownership_eval.pair_agreement({"v": sorted(pred["v"], key=lambda f: f.t)}, pairs, 0.5)
    assert m["agreement"] == 0.5
    bag, other = m["per_object_type"]["bag"], m["per_object_type"]["other"]
    assert bag["agreement"] == 1.0 and bag["n"] == 1 and bag["chance"] == 0.5
    assert other["agreement"] == 0.0 and other["per_label"]["carry"]["n"] == 1


def test_threshold_is_picked_on_the_criterion_and_ties_go_low():
    sweep = {
        0.3: {"meva": {"agreement": 0.4}, "synthetic": {"owner_accuracy": 0.8}},
        0.5: {"meva": {"agreement": 0.5}, "synthetic": {"owner_accuracy": 0.8}},
        0.7: {"meva": {"agreement": 0.6}, "synthetic": {"owner_accuracy": 0.7}},
    }
    assert ownership_eval.tune_score(sweep[0.5], "mean") == pytest.approx(0.65)
    assert ownership_eval.pick_threshold(sweep, "mean") == 0.5  # 0.65 ties 0.7, lower wins
    assert ownership_eval.pick_threshold(sweep, "meva") == 0.7
    assert ownership_eval.pick_threshold(sweep, "synthetic") == 0.3
    with pytest.raises(ValueError):
        ownership_eval.tune_score(sweep[0.5], "f1")


def test_one_run_at_several_thresholds_matches_separate_runs():
    torch = pytest.importorskip("torch")
    import yaml

    from behavior.ownership import learned
    from behavior.ownership.pair_inputs import n_features
    from behavior.ownership.synthetic import generate_scene, load_config

    root = ownership_eval.CONFIGS
    cfg = yaml.safe_load((root / "ownership" / "learned.yaml").read_text())
    rules_cfg = yaml.safe_load((root / "ownership" / "rules.yaml").read_text())
    indicators = yaml.safe_load((root / "indicators.yaml").read_text())["indicators"]
    torch.manual_seed(0)
    net = learned.OwnershipNet("gru", cfg["model"], n_features(cfg)).eval()
    scene = generate_scene(3, 0, *load_config(), n_bystanders=1)
    multi = learned.compute_ownership(scene.tracks, net, cfg, rules_cfg, indicators, [0.2, 0.9])
    for th in (0.2, 0.9):
        one = learned.compute_ownership(
            scene.tracks, net, {**cfg, "inference": {"min_prob": th}}, rules_cfg, indicators
        )
        assert multi[th] == one
    owned = [sum(o.owner_track_id is not None for f in multi[th] for o in f.objects)
             for th in (0.2, 0.9)]  # fmt: skip
    assert owned[0] >= owned[1]


def test_final_test_refuses_a_validation_result_of_another_model(tmp_path):
    val = tmp_path / "val.json"
    val.write_text(json.dumps({"model": "rules", "tune": {"best_threshold": 0.3}}))
    with pytest.raises(SystemExit):
        ownership_eval.main(["--model", "nearest", "--synthetic-test", str(val)])
