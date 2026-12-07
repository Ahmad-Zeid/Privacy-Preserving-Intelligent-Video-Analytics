"""Golden-set candidate listing, on a tiny fake MEVA annotation folder (no downloads)."""

from pathlib import Path

import pytest
import yaml

from perception.labeling import golden_candidates as gc

ROOT = Path(__file__).resolve().parents[1]
CLIP = "2018-03-07.10-55-00.11-00-00.bus.G331"


def act(id2, name, start, end, actors):
    span = [{"tsr0": [start, end]}]
    who = [{"id1": a, "timespan": span} for a in actors]
    return {"act": {"act2": {name: 1.0}, "actors": who, "id2": id2, "timespan": span}}


def write_clip(folder: Path, clip: str = CLIP) -> None:
    """Fps 1, so frames are seconds. Persons 1 and 2, a bag (3), another object (4)."""
    folder.mkdir(parents=True)
    types = [(1, "person"), (2, "person"), (3, "bag"), (4, "other")]
    (folder / f"{clip}.types.yml").write_text(
        yaml.safe_dump([{"types": {"cset3": {t: 1.0}, "id1": i}} for i, t in types])
    )
    boxes = [(1, f) for f in range(0, 5)] + [(2, f) for f in range(3, 8)] + [(3, 4)]
    (folder / f"{clip}.geom.yml").write_text(
        "".join(
            f"- {{'geom': {{'g0': '0 0 9 9', 'id0': {n}, 'id1': {i}, 'ts0': {f}}}}}\n"
            for n, (i, f) in enumerate(boxes)
        )
    )
    acts = [
        act(1, "person_puts_down_object", 4, 4, [1, 3]),
        act(2, "person_transfers_object", 5, 6, [2, 4]),
        act(3, "person_talks_to_person", 0, 7, [1, 2]),  # not an object interaction
    ]
    (folder / f"{clip}.activities.yml").write_text(yaml.safe_dump(acts))


@pytest.fixture
def config(tmp_path):
    cfg = yaml.safe_load((ROOT / gc.CONFIG).read_text())
    clips = tmp_path / "clips.txt"
    clips.write_text(
        f"{CLIP}\r\n2018-03-07.10-55-00.11-00-00.school.G299\r\n"
    )  # CRLF as on Windows
    cfg |= {"clips": str(clips), "fps": 1, "window_seconds": 3}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_counts_flags_and_busiest_window(tmp_path, config):
    write_clip(tmp_path / "meva" / gc.ANNOTATIONS / "kitware/2018-03-07/11")
    rows = gc.list_candidates(tmp_path / "meva", config)
    assert [r["problem"] for r in rows] == ["", "no annotation"]
    r = rows[0]
    assert (r["site"], r["camera"], r["person_tracks"], r["max_person_boxes_in_a_frame"]) == (
        "bus",
        "G331",
        2,
        2,
    )
    assert (r["bags"], r["other_objects"], r["interactions"]) == (1, 1, 2)
    assert (r["put_down"], r["transfer"], r["pick_up"]) == (1, 1, 0)
    assert (r["has_transfer"], r["has_abandon"]) == ("yes", "no")
    # Frames 3-5: first window with both interactions and both people. Talking is not counted.
    assert (r["busy_start_s"], r["busy_end_s"]) == (3, 6)
    assert (r["busy_person_tracks"], r["busy_interactions"]) == (2, 2)


def test_contrib_versions_are_ignored_but_two_kitware_versions_fail(tmp_path, config):
    ann = tmp_path / "meva" / gc.ANNOTATIONS
    write_clip(ann / "kitware/2018-03-07/11")
    write_clip(ann / "contrib/CMU-v2/2018-03-07/11")  # not a configured source
    assert gc.list_candidates(tmp_path / "meva", config)[0]["problem"] == ""
    write_clip(ann / "kitware-meva-training/2018-03-07/11")
    with pytest.raises(ValueError, match="annotation versions"):
        gc.list_candidates(tmp_path / "meva", config)


def test_real_config_reads_held_out_clips():
    cfg = yaml.safe_load((ROOT / gc.CONFIG).read_text())
    assert cfg["clips"] == "data/splits/detector_test.txt"
    for cols in cfg["flags"].values():
        assert set(cols) <= set(cfg["interactions"])
