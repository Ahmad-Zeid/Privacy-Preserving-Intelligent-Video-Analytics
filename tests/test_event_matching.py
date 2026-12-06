"""Event matching (±tolerance, one-to-one) and P/R/F1 counts, on hand-made events."""

import pytest

from contracts.schemas import Event, Evidence
from evaluation.common.event_matching import counts_by_type, match_events, summarize

TOL = 2.0


def ev(t, type_="abandoned_object", video="v1", end=None):
    return Event(
        event_id=f"{video}-{type_}-{t}",
        video_id=video,
        type=type_,
        t_start=t,
        t_end=t + 5 if end is None else end,
        confidence=0.9,
        evidence=Evidence(rule="test"),
    )


def counts(pred, true):
    return counts_by_type(match_events(pred, true, TOL))


def test_match_within_tolerance_inclusive_and_outside():
    c = counts([ev(12.0), ev(30.1)], [ev(10.0), ev(28.0)])["abandoned_object"]
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)  # 2.0 s off matches, 2.1 s off does not


def test_type_and_video_must_agree():
    by_type = counts([ev(10, "handoff"), ev(10, video="v2")], [ev(10)])
    assert by_type["abandoned_object"].tp == 0
    assert by_type["abandoned_object"].fn == 1
    assert by_type["abandoned_object"].fp == 1  # the v2 prediction
    assert by_type["handoff"].fp == 1


def test_each_true_event_matches_once():
    c = counts([ev(10.0), ev(10.5)], [ev(10.0)])["abandoned_object"]
    assert (c.tp, c.fp, c.fn) == (1, 1, 0)


def test_matching_finds_the_most_pairs_not_the_closest_first():
    # Closest-first gives true 1.0 the prediction at 0.9, leaving true 2.5 with 0.0 (2.5 s off).
    pred = [ev(0.9, video="v"), ev(0.0, video="v")]
    true = [ev(1.0, video="v"), ev(2.5, video="v")]
    # true 1.0 -> pred 0.0 (1.0 s), true 2.5 -> pred 0.9 (1.6 s): both match.
    c = counts(pred, true)["abandoned_object"]
    assert (c.tp, c.fp, c.fn) == (2, 0, 0)


def test_precision_recall_f1_and_delay():
    c = counts([ev(11.0), ev(21.0), ev(50.0)], [ev(10.0), ev(20.0), ev(40.0), ev(60.0)])[
        "abandoned_object"
    ]
    assert (c.tp, c.fp, c.fn) == (2, 1, 2)
    assert c.precision == pytest.approx(2 / 3)
    assert c.recall == pytest.approx(0.5)
    assert c.f1 == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert c.mean_delay_s == pytest.approx(1.0)  # both alerts 1 s late


def test_no_predictions_and_no_truth_give_zero_not_errors():
    only_true = counts([], [ev(5.0)])["abandoned_object"]
    only_pred = counts([ev(5.0)], [])["abandoned_object"]
    assert (only_true.precision, only_true.recall, only_true.f1) == (0.0, 0.0, 0.0)
    assert (only_pred.precision, only_pred.recall, only_pred.f1) == (0.0, 0.0, 0.0)
    assert only_true.mean_delay_s is None


def test_summary_micro_and_macro():
    s = summarize(counts([ev(10), ev(10, "handoff")], [ev(10), ev(30, "loitering")]))
    # abandoned (F1 1), handoff (F1 0, false alarm), loitering (F1 0, missed)
    assert s["n_types"] == 3
    assert s["macro_f1"] == pytest.approx(1 / 3, abs=1e-4)
    assert (s["micro"]["tp"], s["micro"]["fp"], s["micro"]["fn"]) == (1, 1, 1)


def test_alert_that_never_stops_matches_but_shows_end_error():
    # Owner came back at 28.6 s, but the alert ran to the end of the video (39.9 s).
    late = counts([ev(10.5, end=39.9)], [ev(10.5, end=28.6)])["abandoned_object"]
    good = counts([ev(10.5, end=28.5)], [ev(10.5, end=28.6)])["abandoned_object"]
    assert late.f1 == good.f1 == 1.0
    assert late.mean_end_error_s == pytest.approx(11.3)
    assert good.mean_end_error_s == pytest.approx(0.1)
    assert late.as_dict()["mean_end_error_s"] == pytest.approx(11.3)
