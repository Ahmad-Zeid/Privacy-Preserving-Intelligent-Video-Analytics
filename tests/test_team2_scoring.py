"""Ownership metrics and the Team 2 scoring command, on tiny synthetic records and the fixtures."""

import json
from pathlib import Path

import pytest
import yaml

from contracts.schemas import ObjectOwnership, OwnershipFrame
from contracts.validate import iter_records
from evaluation.team2.ownership_metrics import owner_metrics
from evaluation.team2.score import main, score

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "contracts" / "fixtures"
IND = yaml.safe_load((ROOT / "configs" / "indicators.yaml").read_text())
OFFSET = 0.05  # half a frame at 10 fps


def frames(owners, fps=10, state="attended", obj=3, video="v"):
    """One OwnershipFrame per entry of `owners` (owner id of object `obj`, or None)."""
    return [
        OwnershipFrame(
            video_id=video,
            t=round(i / fps, 3),
            objects=[
                ObjectOwnership(object_track_id=obj, owner_track_id=o, owner_score=0.5, state=state)
            ],  # fmt: skip
        )
        for i, o in enumerate(owners)
    ]


def test_perfect_prediction():
    true = frames([7] * 20)
    m = owner_metrics(true, true, OFFSET)
    assert m["owner_accuracy"] == 1.0 and m["state_accuracy"] == 1.0
    assert m["time_to_correct_owner"] == {
        "n_stretches": 1, "found_rate": 1.0, "mean_s": 0.0, "median_s": 0.0
    }  # fmt: skip


def test_owner_found_after_one_second():
    m = owner_metrics(frames([None] * 10 + [7] * 10), frames([7] * 20), OFFSET)
    assert m["owner_accuracy"] == 0.5
    assert m["time_to_correct_owner"]["mean_s"] == pytest.approx(1.0)


def test_a_lucky_first_guess_that_flips_is_not_found_early():
    pred = frames([7] * 3 + [9] * 7 + [7] * 10)
    m = owner_metrics(pred, frames([7] * 20), OFFSET)
    assert m["time_to_correct_owner"]["mean_s"] == pytest.approx(1.0)


def test_never_stably_correct_is_not_found():
    m = owner_metrics(frames([7] * 19 + [9]), frames([7] * 20), OFFSET)
    assert m["time_to_correct_owner"]["found_rate"] == 0.0
    assert m["time_to_correct_owner"]["mean_s"] is None


def test_handoff_starts_a_new_stretch():
    true = frames([7] * 10 + [9] * 10)
    pred = frames([7] * 15 + [9] * 5)  # the handoff is noticed 0.5 s late
    m = owner_metrics(pred, true, OFFSET)
    s = m["stretches"]
    assert [x["true_owner"] for x in s] == [7, 9]
    assert [x["time_to_correct_s"] for x in s] == [0.0, pytest.approx(0.5)]
    assert m["owner_accuracy"] == 0.75


def test_unknown_true_owner_is_skipped_for_owner_accuracy_but_not_state():
    true = frames([None] * 5 + [7] * 5)
    m = owner_metrics(frames([7] * 10), true, OFFSET)
    assert m["n_owner_samples"] == 5 and m["owner_accuracy"] == 1.0
    assert m["n_state_samples"] == 10
    assert m["time_to_correct_owner"]["n_stretches"] == 1


def test_sparser_truth_is_paired_with_nearest_prediction():
    true = frames([7] * 10, fps=5)  # 0.0, 0.2, ... 1.8 s
    pred = frames([7] * 20, fps=10)  # 0.0, 0.1, ... 1.9 s
    assert owner_metrics(pred, true, OFFSET)["owner_accuracy"] == 1.0


def test_missing_predicted_frames_count_as_wrong():
    true = frames([7] * 20)
    m = owner_metrics(true[:10], true, OFFSET)  # predictions stop at 1 s
    assert m["owner_accuracy"] == 0.5
    assert m["state_accuracy"] == 0.5


def test_a_missed_detection_does_not_restart_time_to_correct_owner():
    true = frames([7] * 20)
    pred = [f for i, f in enumerate(true) if i not in (5, 15)]  # object missed in 2 frames
    m = owner_metrics(pred, true, OFFSET)
    assert m["owner_accuracy"] == 0.9  # the missed frames still count as wrong here
    assert m["time_to_correct_owner"]["mean_s"] == 0.0  # ...but don't restart the clock
    m = owner_metrics(frames([9] * 5) + pred[5:], true, OFFSET)  # wrong at first
    assert m["time_to_correct_owner"]["mean_s"] == pytest.approx(0.6)  # 0.5 s is missed


def test_detected_accuracy_leaves_out_frames_where_the_object_was_missed():
    true = frames([7] * 10)
    pred = frames([7] * 6 + [9] * 2) + [
        OwnershipFrame(video_id="v", t=f.t, objects=[]) for f in true[8:]
    ]  # 2 frames wrong, 2 frames missed by the detector
    m = owner_metrics(pred, true, OFFSET)
    assert m["owner_accuracy"] == 0.6 and m["owner_accuracy_detected"] == 0.75
    assert m["detected_share"] == 0.8 and m["state_accuracy_detected"] == 1.0


def test_wrong_state_lowers_state_accuracy_only():
    m = owner_metrics(frames([7] * 10, state="carried"), frames([7] * 10), OFFSET)
    assert m["owner_accuracy"] == 1.0 and m["state_accuracy"] == 0.0


def test_fixture_events_score_perfectly_against_themselves():
    evs = list(iter_records("events", FIXTURES / "events.sample.jsonl"))
    own = list(iter_records("ownership", FIXTURES / "ownership.sample.jsonl"))
    s = score(evs, evs, IND, own, own)
    assert s["events"]["micro"]["f1"] == 1.0 and s["events"]["macro_f1"] == 1.0
    assert s["ownership"]["owner_accuracy"] == 1.0


def test_unknown_event_type_is_refused():
    evs = list(iter_records("events", FIXTURES / "events.sample.jsonl"))
    bad = [evs[0].model_copy(update={"type": "abandonned_object"})]
    with pytest.raises(ValueError, match="abandonned_object"):
        score(bad, evs, IND)


def test_predictions_on_unlabeled_videos_warn():
    evs = list(iter_records("events", FIXTURES / "events.sample.jsonl"))
    other = [evs[0].model_copy(update={"video_id": "another_clip"})]
    with pytest.warns(UserWarning, match="another_clip"):
        s = score(evs, evs + other, IND)
    assert s["events"]["micro"]["fp"] == 1


def test_command_line_writes_scores_with_commit(tmp_path, capsys):
    out = tmp_path / "scores.json"
    ev, own = FIXTURES / "events.sample.jsonl", FIXTURES / "ownership.sample.jsonl"
    args = ["--true-events", ev, "--pred-events", ev, "--true-ownership", own,
            "--pred-ownership", own, "--out", out]  # fmt: skip
    assert main([str(a) for a in args]) == 0
    s = json.loads(out.read_text())
    assert s["events"]["micro"]["f1"] == 1.0
    assert "git_commit" in s["run"] and "true_events" in s["run"]["inputs"]
    assert "macro F1" in capsys.readouterr().out
