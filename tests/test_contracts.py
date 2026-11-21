import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts.schemas import Event, Track, TracksFrame
from contracts.validate import main, validate_file

FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "fixtures"


@pytest.mark.parametrize("kind", ["tracks", "ownership", "events"])
def test_fixtures_are_valid(kind):
    assert validate_file(kind, FIXTURES / f"{kind}.sample.jsonl") > 0


def _person(**overrides):
    base = {
        "track_id": 1,
        "cls": "person",
        "bbox": [0, 0, 10, 20],
        "score": 0.9,
        "kpts": [[1, 1, 0.9]] * 17,
    }
    return {**base, **overrides}


def test_bbox_must_be_ordered():
    with pytest.raises(ValidationError):
        Track.model_validate(_person(bbox=[10, 0, 0, 20]))


def test_keypoints_need_17_points():
    with pytest.raises(ValidationError):
        Track.model_validate(_person(kpts=[[1, 1, 0.9]] * 5))


def test_keypoints_only_on_persons():
    with pytest.raises(ValidationError):
        Track.model_validate(_person(cls="backpack"))


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        TracksFrame.model_validate({"video_id": "v", "frame": 0, "t": 0, "tracks": [], "x": 1})


def test_event_time_order():
    line = (FIXTURES / "events.sample.jsonl").read_text().splitlines()[0]
    rec = json.loads(line)
    rec["t_end"] = rec["t_start"] - 1
    with pytest.raises(ValidationError):
        Event.model_validate(rec)


def test_cli_reports_bad_file(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"video_id": "v"}\n')
    assert main(["tracks", str(bad)]) == 1
    assert "bad.jsonl:1" in capsys.readouterr().err
