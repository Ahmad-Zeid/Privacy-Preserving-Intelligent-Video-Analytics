import numpy as np
import pytest

from behavior.actions.thinning import (
    maybe_thin,
    pattern_features,
    pattern_screen,
    posed_mask,
    rule_f1,
    screen_verdict,
    thin,
)
from behavior.actions.windows import PoseWindow


def window(t: int, posed: range) -> PoseWindow:
    k = np.full((t, 17, 3), np.nan, np.float32)
    b = np.full((t, 4), np.nan, np.float32)
    for i in posed:
        k[i], b[i] = i, (0, 0, 10, 100 + i)
    return PoseWindow(k, b, np.full((t, 4), np.nan, np.float32))


def test_crop_keeps_consecutive_posed_points_and_empties_the_rest():
    w = window(32, range(4, 28))  # 24 posed points
    c = thin(w, "crop", 8, np.random.default_rng(0))
    idx = np.flatnonzero(posed_mask(c))
    assert len(idx) == 8 and np.all(np.diff(idx) == 1)  # no gaps
    assert np.all(c.kpts[idx, 0, 0] == idx)  # the kept points are the original ones
    gone = np.setdiff1d(np.arange(4, 28), idx)
    assert np.isnan(c.person_boxes[gone]).all()  # emptied like unboxed MEVA frames
    assert w.pose_frames() == 24  # input not mutated


def test_stride_samples_one_point_per_segment_and_keeps_the_span():
    w = window(32, range(0, 32))
    s = thin(w, "stride", 8, np.random.default_rng(1))
    idx = np.flatnonzero(posed_mask(s))
    assert len(idx) == 8
    assert all(4 * j <= i < 4 * (j + 1) for j, i in enumerate(idx))  # one per segment of 4
    assert idx[0] < 4 and idx[-1] >= 28  # span about the whole window


def test_thin_is_a_no_op_when_the_window_is_short_enough():
    w = window(32, range(10, 16))
    assert thin(w, "crop", 8, np.random.default_rng(0)) is w
    with pytest.raises(ValueError):
        thin(w, "shuffle", 8, np.random.default_rng(0))


def test_no_thinning_draws_no_random_numbers():
    w = window(32, range(32))
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    for cfg in (None, {}, {"mode": "none", "p": 1.0, "min_points": 8}):
        assert maybe_thin(w, cfg, rng) is w
    assert rng.bit_generator.state == before  # baselines train bit-identically


def test_maybe_thin_counts_stay_between_min_points_and_window():
    w = window(32, range(32))
    rng = np.random.default_rng(0)
    cfg = {"mode": "crop", "p": 1.0, "min_points": 8}
    counts = [maybe_thin(w, cfg, rng).pose_frames() for _ in range(300)]
    assert min(counts) == 8 and max(counts) == 32
    never = {"mode": "crop", "p": 0.0, "min_points": 8}
    assert all(maybe_thin(w, never, rng) is w for _ in range(20))


def test_pattern_features_describe_count_span_and_gaps():
    m = np.zeros(16, bool)
    m[[2, 3, 4, 8, 9]] = True
    f = pattern_features(m)
    assert f == {"count": (5,), "count_span": (5, 8), "pattern": (5, 8, 2, 2), "gaps": (True,)}
    assert pattern_features(np.zeros(4, bool))["count"] == (0,)


def test_rule_f1_is_one_when_the_key_is_the_label_and_chance_level_when_constant():
    assert rule_f1([(1,), (2,)] * 3, [0, 1] * 3, [(1,), (2,)], [0, 1], 2) == 1.0
    assert rule_f1([(1,)] * 4, [0, 0, 0, 1], [(1,), (1,)], [0, 1], 2) == pytest.approx(1 / 3)


def test_crop_lowers_the_fill_pattern_cue_without_adding_one():
    short = [window(32, range(12, 20)) for _ in range(40)]  # class 0: 8 points
    long = [window(32, range(0, 32)) for _ in range(40)]  # class 1: full window
    ws, y = short + long, [0] * 40 + [1] * 40
    r = pattern_screen(ws, y, ws, y, ["a", "b"], {"mode": "crop", "p": 1.0, "min_points": 8})
    assert r["none"]["rule_macro_f1"]["count"] == 1.0  # the count gives the class away
    assert r["thinned"]["rule_macro_f1"]["count"] < 0.9  # after cropping it no longer does
    assert r["passes"] and r["reduction"] > 0
    assert r["thinned"]["per_class"]["b"]["gap_share"] == 0.0  # crop never makes gaps


def test_stride_gaps_in_long_activities_only_fail_the_screen():
    short = [window(32, range(12, 20)) for _ in range(40)]  # never thinned (8 points)
    long = [window(32, range(0, 32)) for _ in range(40)]
    ws, y = short + long, [0] * 40 + [1] * 40
    r = pattern_screen(ws, y, ws, y, ["a", "b"], {"mode": "stride", "p": 1.0, "min_points": 8})
    assert r["thinned"]["per_class"]["b"]["gap_share"] > 0.8  # gaps only in the long class
    assert r["thinned"]["rule_macro_f1"]["gaps"] > r["none"]["rule_macro_f1"]["gaps"] + 0.3
    assert not r["no_gap_cue"] and not r["passes"]


def test_screen_verdict_flags_a_new_cue_and_a_gap_cue():
    none = {"count": 0.5, "count_span": 0.5, "pattern": 0.5, "gaps": 0.2}
    ok = screen_verdict(none, {"count": 0.3, "count_span": 0.3, "pattern": 0.3, "gaps": 0.2})
    assert ok["passes"] and ok["reduction"] == pytest.approx(0.2)
    gaps = screen_verdict(none, {"count": 0.3, "count_span": 0.3, "pattern": 0.45, "gaps": 0.4})
    assert not gaps["passes"] and gaps["no_new_cue"] and not gaps["no_gap_cue"]
    worse = screen_verdict(none, {"count": 0.6, "count_span": 0.6, "pattern": 0.6, "gaps": 0.2})
    assert not worse["passes"] and not worse["no_new_cue"]


torch = pytest.importorskip("torch")


def test_pad_full_fills_every_point_with_the_nearest_pose_and_keeps_motion():
    from behavior.actions.window_study import intervene

    w = window(10, range(3, 7))
    p = intervene(w, "pad_full", 8)
    assert p.pose_frames() == 10
    assert np.all(p.kpts[:4, 0, 0] == 3) and np.all(p.kpts[6:, 0, 0] == 6)  # held still
    assert np.all(p.kpts[3:7, 0, 0] == [3, 4, 5, 6])  # the activity's motion unchanged
    assert w.pose_frames() == 4


def rows(values: dict) -> list[dict]:
    out = []
    for (f, v, s, c), f1 in values.items():
        out.append({"frames": f, "variant": v, "seed": s, "condition": c, "macro_f1": f1})
    return out


def test_paired_deltas_and_selection_rule():
    from behavior.actions.window_study import aggregate, paired_deltas, select_config

    def table(b8, b32, crop32):
        vals = {}
        for s in range(3):
            e = 0.01 * s  # seed effect shared by all configurations: SD 0.01, SE 0.0058
            for c in b8:
                vals[(8, "base", s, c)] = b8[c] + e
                vals[(32, "base", s, c)] = b32[c] + e
                vals[(32, "crop", s, c)] = crop32[c] + e
        return rows(vals)

    b8 = {"original": 0.56, "central_k": 0.56, "pad_full": 0.55, "freeze": 0.15}
    b32 = {"original": 0.68, "central_k": 0.34, "pad_full": 0.40, "freeze": 0.20}
    crop = {"original": 0.67, "central_k": 0.60, "pad_full": 0.62, "freeze": 0.18}
    rs = table(b8, b32, crop)
    d = {(x["variant"], x["condition"]): x for x in paired_deltas(rs)}
    assert d[("crop", "central_k")]["delta_mean"] == pytest.approx(0.26)
    assert d[("crop", "central_k")]["delta_sd"] == pytest.approx(0.0)  # same seed offsets
    agg = {(a["frames"], a["variant"], a["condition"]): a for a in aggregate(rs, "macro_f1")}
    assert agg[(32, "crop", "original")]["n_seeds"] == 3
    # realistic performance first: crop is 0.01 below base W32, more than one SE (0.0058)
    sel = select_config(rs)
    assert sel["selected"] == {"frames": 32, "variant": "base"}  # the probes cannot override
    # within one SE on original: the deployment proxy breaks the tie
    crop_tied = {**crop, "original": 0.677}
    sel = select_config(table(b8, b32, crop_tied))
    assert {(a["frames"], a["variant"]) for a in sel["within_one_se_original"]} == {
        (32, "base"),
        (32, "crop"),
    }
    assert sel["selected"] == {"frames": 32, "variant": "crop"}
    # tied on both: the simpler configuration (no thinning)
    sel = select_config(table(b8, b32, {**crop_tied, "pad_full": 0.397}))
    assert sel["selected"] == {"frames": 32, "variant": "base"}
    with pytest.raises(ValueError):
        select_config(rs, min_seeds=4)


def test_screening_keeps_only_contenders_and_is_marked_exploratory():
    from behavior.actions.window_study import contenders, restrict_plan

    vals = {}
    for s in range(2):  # two screening seeds, seed effect +-0.005 shared by all
        e = 0.01 * s - 0.005
        for (f, v), m in {(8, "base"): 0.56, (32, "base"): 0.68, (32, "crop"): 0.675}.items():
            vals[(f, v, s, "original")] = m + e + (0.002 if (v == "crop" and s) else 0.0)
    c = contenders(rows(vals), k_se=2.0)
    assert c["exploratory"] and c["n_seeds"] == 2
    assert {(k["frames"], k["variant"]) for k in c["keep"]} == {(32, "base"), (32, "crop")}
    assert [(k["frames"], k["variant"]) for k in c["dropped"]] == [(8, "base")]
    plan = {
        "base": {"sizes": [8, 16, 32], "thinning": None},
        "crop": {"sizes": [16, 32], "thinning": {"mode": "crop"}},
    }
    assert restrict_plan(plan, c["keep"]) == {
        "base": {"sizes": [32], "thinning": None},
        "crop": {"sizes": [32], "thinning": {"mode": "crop"}},
    }
    one_seed = {k: v for k, v in vals.items() if k[2] == 0}
    assert len(contenders(rows(one_seed))["keep"]) == 3  # no SD estimate: nothing dropped
