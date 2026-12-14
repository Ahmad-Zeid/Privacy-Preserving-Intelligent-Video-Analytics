import json

import pytest

from evaluation.team2.p1_test_report import consolidate, main, tables

SEEDS = ("W32-s0", "W32-s1")
CLASSES = ["a", "b"]
HEIGHTS = ("<50", "50-100", "100-200", ">=200")


def _model(f1: float) -> dict:
    return {
        "n_clips": 3,
        "macro_f1": f1,
        "macro_f1_ci_clip_bootstrap": [f1 - 0.05, f1 + 0.05],
        "accuracy": f1 + 0.01,
        "per_class": {"f1": [f1, f1]},
        "by_person_height": {h: {"n": 5, "macro_f1": f1} for h in HEIGHTS},
        "by_site": {
            "bus": {"n": 10, "macro_f1": f1, "accuracy": f1, "class_support": {"a": 4, "b": 0}}
        },
        "golden_sensitivity": {"all": {"n": 20, "n_clips": 3, "macro_f1": f1}},
        "n_abstained": 0,
    }


def _inputs(dropped: int = 0):
    final = {
        "code": {"commit": "abc1234", "dirty": False},
        "config": {
            "val_recheck_atol": 1e-4,
            "frozen_fusion_weights": {"mvitv2_s": {s: 0.5 for s in SEEDS}},
        },
        "seeds": {s: {"val_recheck_max_abs_diff": 0.0} for s in SEEDS},
    }
    diff = {"diff": 0.1, "ci": [0.05, 0.15]}
    shared = {
        "n": 20,
        "dropped": {"only_a": dropped, "only_b": 0},
        "keypoint": _model(0.6),
        "mvitv2_s": _model(0.8),
        "fused": _model(0.85),
        "mvitv2_s_minus_keypoint": diff,
        "fused_minus_mvitv2_s": {"diff": 0.05, "ci": [-0.01, 0.1]},
        "fused_minus_keypoint": diff,
    }
    tc = {
        "seeds": {s: {"shared": shared} for s in SEEDS},
        "deliberate_clips": ["G1"],
        "golden_clips": 2,
    }
    q = {"macro_f1": 0.5, "accuracy": 0.5, "macro_f1_ci_clip_bootstrap": [0.4, 0.6]}
    qs = {
        "n_subset": 8,
        "subset_class_counts": {"a": 4, "b": 4},
        "seeds": {
            s: {
                "keypoint": q,
                "mvitv2_s": q,
                "fused": q,
                "qwen3_vl": q,
                "missing_from_keypoint_or_rgb": 0,
                "qwen3_vl_minus_keypoint": diff,
            }
            for s in SEEDS
        },
    }
    vc = {
        "seeds": {
            s: {
                "mvitv2_s": {
                    "mvitv2_s_minus_keypoint": diff,
                    "fusion": {
                        "fused_minus_rgb_out_of_fold": diff,
                        "fused_minus_keypoint_out_of_fold": diff,
                    },
                }
            }
            for s in SEEDS
        }
    }
    vn = {
        "val_actions": {
            "classes": CLASSES,
            "keypoint_macro_f1_per_seed": [0.62, 0.64],
            "rgb_macro_f1_per_seed": [0.79, 0.79],
            "fusion_macro_f1_per_seed": [0.84, 0.84],
            "keypoint_per_class_f1_mean": [0.6, 0.6],
            "rgb_per_class_f1_mean": [0.8, 0.8],
            "fusion_per_class_f1_mean": [0.8, 0.8],
        }
    }
    dev = {"official": False, "decision_status_at_run": "Proposed", "protocol_sha256": "ee94"}
    return final, tc, qs, vc, vn, dev


def test_consolidate_gathers_means_and_val_gaps():
    n = consolidate(*_inputs())
    assert n["run"]["n_test"] == 20 and n["run"]["official"] is False
    kp = n["models"]["keypoint"]
    assert kp["test_macro_f1"]["mean"] == pytest.approx(0.6)
    assert kp["test_minus_val"] == pytest.approx(-0.03)
    assert kp["test_by_site"]["bus"]["classes_present"] == 1
    assert n["paired"]["mvitv2_s_minus_keypoint"]["test"]["all_ci_exclude_zero"]
    assert not n["paired"]["fused_minus_mvitv2_s"]["test"]["all_ci_exclude_zero"]
    md = tables(n)
    assert "Qwen3-VL" in md and "fusion − RGB" in md and "| no |" in md


def test_dropped_windows_are_refused():
    with pytest.raises(ValueError, match="dropped"):
        consolidate(*_inputs(dropped=1))


def _write_run(tmp_path):
    final, tc, qs, vc, vn, dev = _inputs()
    run = tmp_path / "run"
    run.mkdir()
    for name, obj in [
        ("final.json", final),
        ("test_compare.json", tc),
        ("qwen_subset_compare_test.json", qs),
        ("PROTOCOL_DEVIATION.json", dev),
    ]:
        (run / name).write_text(json.dumps(obj))
    (tmp_path / "vc.json").write_text(json.dumps(vc))
    (tmp_path / "vn.json").write_text(json.dumps(vn))
    out = tmp_path / "out"
    args = ["--run", str(run), "--val-compare", str(tmp_path / "vc.json")]
    return args + ["--val-numbers", str(tmp_path / "vn.json"), "--out", str(out)], out


def test_cli_writes_numbers_and_tables(tmp_path):
    args, out = _write_run(tmp_path)
    main(args)
    numbers = json.loads((out / "p1_test_numbers.json").read_text())
    assert numbers["run"]["commit"]["commit"] == "abc1234"
    assert (out / "p1_test_tables.md").exists()


def test_cli_draws_three_figures(tmp_path):
    pytest.importorskip("matplotlib")
    args, out = _write_run(tmp_path)
    main([*args, "--figures", str(out / "fig")])
    assert len(list((out / "fig").glob("*.png"))) == 3
