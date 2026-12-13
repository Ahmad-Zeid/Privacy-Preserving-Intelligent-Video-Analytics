"""Golden event audit and the held-out event run's guards, on tiny hand-written files (CPU)."""

import json

import pytest
from test_meva_events import write_clip  # same folder: pytest puts it on sys.path

from contracts.schemas import Event
from evaluation.team2 import golden_audit as ga
from evaluation.team2 import golden_eval as ge

CLIP = "2018-03-07.11-00-00.11-05-00.bus.G331"  # golden C


def sheet(tmp_path, rows):
    """Label sheet, its events.jsonl (as the converter writes it) and the clip list."""
    csv = tmp_path / "labels.csv"
    csv.write_text(
        "clip,type,t_start,t_end,note\n" + "".join(f"{CLIP},{t},{a},{b},n\n" for t, a, b in rows)
    )
    events = tmp_path / "events.jsonl"
    ev = {"rule": "human_label", "values": {"annotator": "x", "note": "n"}}
    events.write_text("".join(
        Event(event_id=f"g{i}", video_id=CLIP, type=t, t_start=a, t_end=b, confidence=1.0,
              evidence=ev).model_dump_json() + "\n"
        for i, (t, a, b) in enumerate(rows)
    ))  # fmt: skip
    clips = tmp_path / "clips.txt"
    clips.write_text("\n".join(ga.golden_event_clips()) + "\n")
    write_clip(tmp_path / "ann", CLIP, [("person_puts_down_object", [1, 10], (90, 120))])
    return csv, events, clips, tmp_path / "ann"


def test_a_consistent_sheet_passes_and_counts_per_clip(tmp_path):
    res = ga.audit(
        *sheet(tmp_path, [("unattended_object", 4.0, 9.0), ("abandoned_object", 5.0, 9.0)])
    )
    assert res["errors"] == []
    assert res["events_per_clip"][CLIP]["unattended_object"] == 1
    assert res["events"][0]["meva_activities_near"] == [("put_down", 3.0, 4.0)]
    assert res["clip_seconds"][CLIP] == 300.0
    assert res["unscorable_types"] == sorted(ga.ZONE_TYPES)


def test_abandoned_outside_unattended_and_bad_times_are_errors(tmp_path):
    res = ga.audit(*sheet(tmp_path, [("abandoned_object", 5.0, 9.0), ("handoff", 290.0, 310.0)]))
    assert any("no unattended stretch contains it" in e for e in res["errors"])
    assert any("outside 0-300.0" in e for e in res["errors"])


def test_a_jsonl_that_differs_from_the_sheet_is_an_error(tmp_path):
    csv, events, clips, ann = sheet(tmp_path, [("handoff", 4.0, 6.0)])
    e = json.loads(events.read_text())
    e["t_start"] = 4.5
    events.write_text(json.dumps(e) + "\n")
    assert "does not match the label sheet" in " ".join(ga.audit(csv, events, clips, ann)["errors"])


def test_the_held_out_run_refuses_any_other_clip_list():
    with pytest.raises(SystemExit, match="exactly the golden event clips"):
        ge.check_clips(["2018-03-05.13-10-00.13-15-00.hospital.G341"])
    ge.check_clips(list(reversed(ga.golden_event_clips())))  # order does not matter


def test_the_held_out_run_refuses_a_second_run_without_a_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(ge, "check_committed", lambda: None)
    clips = tmp_path / "clips.txt"
    clips.write_text("\n".join(ga.golden_event_clips()))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "golden_eval.json").write_text("{}")
    with pytest.raises(SystemExit, match="rerun-reason"):
        ge.run(tmp_path / "t.jsonl", clips, tmp_path, tmp_path / "out")


def test_per_class_counts_an_abstention_as_wrong_in_its_own_column():
    import numpy as np

    from evaluation.team2.p1_final_figures import per_class

    r = per_class(np.array([0, 0, 1, 1]), np.array([0, -1, 1, 0]), 2)
    assert r["confusion"] == [[1, 0, 1], [1, 1, 0]]
    assert r["recall"] == [0.5, 0.5]
    assert r["precision"] == [0.5, 1.0]
