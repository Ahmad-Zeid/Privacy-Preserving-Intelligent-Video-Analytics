"""Golden set sampling, on made-up clip lists (no downloads, no MEVA annotations)."""

from pathlib import Path

import pytest
import yaml

from perception.labeling import golden_sample as gs

ROOT = Path(__file__).resolve().parents[1]


def clips_of(site: str, n: int) -> list[str]:
    return [f"2018-03-07.10-{m:02d}-00.10-{m + 5:02d}-00.{site}.G{m:03d}" for m in range(n)]


CLIPS = clips_of("school", 13) + clips_of("bus", 6) + clips_of("hospital", 3)


def config(**changes) -> dict:
    cfg = yaml.safe_load(gs.CONFIG.read_text())
    cfg["detection"]["frames"] = 20
    cfg["tracking"]["clips"] = 4
    cfg["events"] = [{"clip": CLIPS[0], "time": "01:00", "note": "test"}]
    return cfg | changes


def everyone_everywhere(clip: str) -> dict[int, set[int]]:
    return {f: {1} for f in range(0, 9000)}


def test_allocate_is_proportional_with_largest_remainder():
    assert gs.allocate(100, {"school": 65, "bus": 30, "hospital": 16}) == {
        "school": 59,
        "bus": 27,
        "hospital": 14,
    }
    assert gs.allocate(6, {"school": 65, "bus": 30, "hospital": 16}) == {
        "school": 3,
        "bus": 2,
        "hospital": 1,
    }


def test_same_seed_same_set_other_seed_other_set():
    a = gs.draw(config(), CLIPS, everyone_everywhere)
    assert a == gs.draw(config(), CLIPS, everyone_everywhere)
    assert a["detection"] != gs.draw(config(seed=7), CLIPS, everyone_everywhere)["detection"]


def test_detection_frames_are_spread_and_on_the_grid():
    rows = gs.sample_detection(CLIPS, config(), 2026)
    # 20 frames over 13/6/3 clips -> 12/5/3; no clip gets two while another of its site has none
    per_site = {s: sum(r["site"] == s for r in rows) for s in ("school", "bus", "hospital")}
    assert per_site == {"school": 12, "bus": 5, "hospital": 3}
    assert len({r["clip"] for r in rows}) == 20
    assert all(r["time_s"] % 20 == 0 and r["time_s"] < 300 for r in rows)
    assert all(r["frame"] == r["time_s"] * 30 for r in rows)
    more = gs.sample_detection(clips_of("bus", 2), config(), 2026)  # 20 frames, 2 clips: 10 each
    assert sorted(sum(r["clip"] == c for r in more) for c in clips_of("bus", 2)) == [10, 10]
    assert len({(r["clip"], r["time_s"]) for r in more}) == 20  # never the same frame twice


def test_label_order_prefix_is_the_smaller_sample_and_more_frames_only_append():
    sizes = {"bus": 6, "hospital": 3, "school": 13}
    cfg = config()
    cfg["detection"]["frames"] = 40
    rows = gs.sample_detection(CLIPS, cfg, 2026)
    assert [r["label_order"] for r in rows] == list(range(1, 41))
    for n in (1, 5, 13, 20, 33):
        cfg["detection"]["frames"] = n
        assert gs.sample_detection(CLIPS, cfg, 2026) == rows[:n]  # first n = the n-frame sample
        assert {s: sum(r["site"] == s for r in rows[:n]) for s in sizes} == gs.allocate(n, sizes)
    # one frame per clip of a site before any clip of that site gets a second one
    for s, n_clips in sizes.items():
        first = [r["clip"] for r in rows if r["site"] == s][:n_clips]
        assert len(set(first)) == n_clips


def test_allocation_never_takes_items_away_as_the_total_grows():
    sizes = {"bus": 30, "hospital": 16, "school": 65}
    for n in range(200):
        a, b = gs.allocate(n, sizes), gs.allocate(n + 1, sizes)
        assert all(b[k] >= a[k] for k in sizes) and sum(b.values()) == n + 1


def test_tracking_windows_contain_a_person_and_skip_empty_clips():
    busy = CLIPS[13]  # the only bus clip with a person, between 100 s and 101 s
    seen = {busy: {f: {7} for f in range(3000, 3030)}}
    cfg = config()
    cfg["tracking"]["clips"] = 1
    rows = gs.sample_tracking(clips_of("bus", 6), cfg, 2026, lambda c: seen.get(c, {}))
    (r,) = rows
    assert r["clip"] == busy
    assert r["start_s"] <= 100 < r["end_s"]
    assert r["end_s"] - r["start_s"] == 10
    assert all(c in clips_of("bus", 6) for c in r["replaced"].split())
    assert any(seen[busy].get(f) for f in gs.window_frames(r["start_s"], cfg))
    with pytest.raises(ValueError, match="annotated person"):
        gs.sample_tracking(clips_of("bus", 6), cfg, 2026, lambda c: {})


def test_events_must_be_held_out_and_clip_list_is_the_union(tmp_path):
    parts = gs.draw(config(), CLIPS, everyone_everywhere)
    union = {r["clip"] for p in ("detection", "tracking", "events") for r in parts[p]}
    assert parts["clips"] == sorted(union)
    assert parts["events"][0]["selection"] == "deliberate"
    cfg = config(events=[{"clip": "2018-03-15.15-15-00.15-20-00.bus.G331", "time": "", "note": ""}])
    with pytest.raises(ValueError, match="not in the held-out list"):
        gs.draw(cfg, CLIPS, everyone_everywhere)
