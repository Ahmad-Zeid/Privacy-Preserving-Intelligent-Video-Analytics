"""Active-learning analysis on toy data: re-predicted golden A, sanity check, tables, paired
bootstrap, labeling cost, what each strategy picked, figures. CPU only, no downloads: a fake
model and a fake scorer stand in for RF-DETR and COCOeval."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from evaluation.team1.detection_map import ClassMatches
from perception.active_learning.analysis import (
    comparisons,
    edit_counts,
    labeling_cost,
    map_draws,
    mark_roles,
    pick_stats,
    resample_weights,
    results_table,
    run_analysis,
    sanity_check,
    seed_summary,
)
from perception.active_learning.golden_dets import detections_path, model_list, predict_golden

CLASSES = ["person", "bag"]
GOLDEN_FRAMES = 8
SEEDS = [0, 1, 2]
# How many golden frames (of 8) each seed-0 model finds; seeds 1-2 are seed 0 + an offset.
QUALITY = {
    "x0-coco": 2,
    "round_1-random": 4,
    "round_1-least_confident": 6,
    "round_1-control": 3,
    "round_2-random": 5,
    "round_2-least_confident": 8,
    "round_2-control": 4,
}
SEED_OFFSET = {0: 0.0, 1: 0.01, 2: -0.01}


def clip(i, site="school"):
    return f"2018-03-0{i}.14-00-00.14-05-00.{site}.G{i}"


def frame(i, site="school"):
    return f"{clip(i, site)}/0000{i}.jpg"


# --- fakes -------------------------------------------------------------------------------------


def fake_results(quality, image_ids, category_ids):
    """One box per image and class: score 0.9 (right) on the first `quality` images, else 0.1."""
    out = []
    for n, image_id in enumerate(image_ids):
        for cat in category_ids:
            score = 0.9 if n < quality else 0.1
            out.append({"image_id": image_id, "category_id": cat, "bbox": [0, 0, 1, 1]})
            out[-1]["score"] = score
    return out


def fake_evaluate(gt_path, results):
    """Stands in for COCOeval: a box is right iff score > 0.5; one label per image and class."""
    gt = json.loads(Path(gt_path).read_text())
    ids = [i["id"] for i in gt["images"]]
    classes = [c["name"] for c in gt["categories"]]
    matches, summary = [], {}
    for c in gt["categories"]:
        mine = [r for r in results if r["category_id"] == c["id"]]
        scores = [r["score"] for r in mine]
        right = np.array([[r["score"] > 0.5 for r in mine]])
        group = [ids.index(r["image_id"]) for r in mine]
        matches.append(ClassMatches(scores, right, group, np.ones(len(ids))))
        ap = round(matches[-1].ap(np.ones(len(ids))), 4)
        summary[c["name"]] = {"AP": ap, "AP50": ap, "AP_small": None}
    summary["all"] = {
        "AP": round(float(np.mean([summary[c]["AP"] for c in classes])), 4),
        "AP50": round(float(np.mean([summary[c]["AP50"] for c in classes])), 4),
        "AP_small": None,
    }
    return {"classes": classes, "matches": matches, "summary": summary}


class FakeModel:
    """Predicts from a quality: right boxes on the first `quality` pictures it sees per call set."""

    def __init__(self, quality):
        self.quality, self.calls = quality, []

    def predict(self, rgb, threshold):
        self.calls.append(threshold)
        n = int(rgb[0, 0, 0])  # the fake reader writes the image number into the first pixel
        damaged = bool(rgb[0, 0, 1])
        good = n < self.quality and not damaged
        score = 0.9 if good else 0.1

        class Det:
            xyxy = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], float)
            confidence = np.array([score, score, 0.5])
            data = {"class_name": np.array(["person", "briefcase", "bus"])}

        return Det()


# --- the toy experiment on "Drive" -------------------------------------------------------------


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def coco(frames_boxes, classes=CLASSES):
    """{frame: [(class, [x, y, w, h])]} -> COCO."""
    out = {"images": [], "annotations": []}
    out["categories"] = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    for name, boxes in frames_boxes.items():
        out["images"].append({"id": len(out["images"]) + 1, "file_name": name})
        for cls, box in boxes:
            out["annotations"].append(
                {"id": len(out["annotations"]) + 1, "image_id": len(out["images"])}
                | {"category_id": classes.index(cls) + 1, "bbox": box}
            )
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


PICKS = {
    1: {"random": [1, 2], "least_confident": [2, 3]},
    2: {"random": [4, 5], "least_confident": [1, 6]},  # 1: reused from round 1 (random's)
}
SITE = {1: "school", 2: "school", 3: "bus", 4: "bus", 5: "hospital", 6: "school"}
# Corrected boxes per frame number; drafts (SAM 3) per frame number.
CORRECTED = {
    1: [("person", [0, 0, 10, 10]), ("bag", [50, 50, 20, 20])],
    2: [("person", [0, 0, 100, 100])],
    3: [],
    4: [("bag", [0, 0, 40, 40])],
    5: [("person", [0, 0, 10, 10])],
    6: [("person", [0, 0, 50, 50]), ("person", [100, 100, 50, 50])],
}
DRAFTS = {
    1: [("person", [0, 0, 10, 10]), ("person", [50, 50, 20, 20])],  # kept, relabeled
    2: [("person", [0, 0, 80, 80]), ("bag", [300, 300, 10, 10])],  # resized, deleted
    3: [],
    4: [("bag", [0, 0, 40, 40])],
    5: [],  # added
    6: [("person", [0, 0, 50, 50])],  # kept + added
}
MINUTES = {1: 2.0, 2: 2.0, 3: 3.0, 4: 1.0, 5: 1.0, 6: 4.0}


def name_of(n):
    return frame(n, SITE[n])


def make_experiment(tmp_path):
    """Configs, golden A, every run.json, picks, CVAT drafts/corrections, labeling time."""
    runs, data = tmp_path / "runs", tmp_path / "data"
    golden = {"dataset": "golden", "split": "test", "rename": {"briefcase": "bag"}}
    golden_cfg = tmp_path / "golden.yaml"
    golden_cfg.write_text(yaml.safe_dump(golden))
    exp = {"name": "al-toy", "classes": CLASSES, "strategies": ["random", "least_confident"]}
    exp |= {"rounds": 2, "control_frames": "random", "checkpoint_file": "last_ema.pth"}
    exp |= {"training": {"seeds": SEEDS}, "golden": str(golden_cfg), "student": {"model": "m"}}
    exp_cfg = tmp_path / "al.yaml"
    exp_cfg.write_text(yaml.safe_dump(exp))
    acfg = yaml.safe_load(Path("configs/active_learning/analysis_v1.yaml").read_text())
    acfg["experiment"] = str(exp_cfg)
    acfg["bootstrap"]["resamples"] = 300
    acfg["primary_comparison"]["frames"] = 4  # the toy's last budget (60 in the real experiment)
    cfg = tmp_path / "analysis.yaml"
    cfg.write_text(yaml.safe_dump(acfg))

    gt = {"images": [{"id": i + 1, "file_name": f"g{i}.jpg"} for i in range(GOLDEN_FRAMES)]}
    gt["categories"] = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    gt["annotations"] = []
    gt_path = data / "golden/test/_annotations.coco.json"
    write_json(gt_path, gt)
    for i in range(GOLDEN_FRAMES):
        (gt_path.parent / f"g{i}.jpg").write_bytes(bytes([i]))
    sha = hashlib.sha256(gt_path.read_bytes()).hexdigest()[:12]

    ids, cats = [i["id"] for i in gt["images"]], [1, 2]
    for m in model_list(exp, runs):
        q = QUALITY[m["model"]]
        clean = fake_evaluate(gt_path, fake_results(q, ids, cats))["summary"]
        damaged = fake_evaluate(gt_path, fake_results(q - 1, ids, cats))["summary"]
        for seed in [None] if m["round"] == 0 else SEEDS:
            scores = {"labels_sha256": sha}
            by = 0.0 if seed is None else SEED_OFFSET[seed]
            both = {"clean": shift(clean, by), "damaged": shift(damaged, by)}
            run = {"frames_labeled": 0, "round": m["round"], "strategy": m["strategy"]}
            if seed is None:
                scores["ready_made"] = both
                folder = runs / "x0-coco"
            else:
                scores |= {"ready_made": {}, "fine_tuned": both}
                run |= {"seed": seed, "frames_labeled": 2 * m["round"]}
                run["labels"] = "sam3_raw" if m["strategy"] == "control" else "corrected"
                folder = runs / f"round_{m['round']}" / m["strategy"] / f"seed_{seed}"
                (folder / "metrics.csv").parent.mkdir(parents=True, exist_ok=True)
                (folder / "metrics.csv").write_text("epoch,val/mAP_50_95\n0,0.2\n9,0.31\n")
            write_json(folder / "run.json", run | {"scores": scores})

    for k, picks in PICKS.items():
        out = runs / f"round_{k}"
        before = {n for j in range(1, k) for ns in PICKS[j].values() for n in ns}
        job_of, rows = {}, []
        for s, ns in picks.items():
            for rank, n in enumerate(ns, 1):
                job = "reused" if n in before else job_of.setdefault(n, s)
                rows.append({"round": k, "strategy": s, "rank": rank, "frame": name_of(n)})
                rows[-1] |= {"clip": clip(n, SITE[n]), "score": 0.5, "job": job}
        write_csv(out / "picks.csv", rows)
        labeled = [n for n in job_of]
        write_json(out / "corrections.json", coco({name_of(n): CORRECTED[n] for n in labeled}))
        manifest, timing = [], []
        for job in dict.fromkeys(job_of.values()):
            mine = [n for n, j in job_of.items() if j == job]
            drafts = coco({name_of(n).replace("/", "__"): DRAFTS[n] for n in mine})
            write_json(out / "cvat" / job / "prelabels_coco.json", drafts)
            for n in mine:
                manifest.append({"job": job, "cvat_name": name_of(n).replace("/", "__")})
                manifest[-1] |= {"frame": name_of(n)}
        write_csv(out / "cvat/manifest.csv", manifest)
        for n, job in job_of.items():
            who = ";".join(s for s, ns in picks.items() if n in ns)
            timing.append({"round": k, "frame": name_of(n), "job": job, "strategies": who})
            timing[-1] |= {"minutes": MINUTES[n], "reused_from_round": ""}
        for n in sorted({n for ns in picks.values() for n in ns} & before):
            who = ";".join(s for s, ns in picks.items() if n in ns)
            timing.append({"round": k, "frame": name_of(n), "job": "reused", "strategies": who})
            timing[-1] |= {"minutes": MINUTES[n], "reused_from_round": 1}
        write_csv(out / "labeling_time.csv", timing)
        human = sum(MINUTES[n] for n in labeled)
        write_json(out / "labeling_time.json", {"human_minutes": human})
    return cfg, exp, runs, data, gt_path


def shift(summary, by):
    return {
        k: {m: (None if v is None else round(v + by, 4)) for m, v in d.items()}
        for k, d in summary.items()
    }


def write_detections(exp, runs, gt_path):
    gt = json.loads(gt_path.read_text())
    ids = [i["id"] for i in gt["images"]]
    for m in model_list(exp, runs):
        for pictures, drop in (("clean", 0), ("damaged", 1)):
            results = fake_results(QUALITY[m["model"]] - drop, ids, [1, 2])
            write_json(detections_path(runs, m["model"], pictures), {"results": results})


# --- bootstrap ---------------------------------------------------------------------------------


def toy_matches(right_frames, n=GOLDEN_FRAMES, classes=2):
    """Each class: one box per frame, right on `right_frames`."""
    out = []
    for _ in range(classes):
        right = np.array([[i in right_frames for i in range(n)]])
        scores = [0.9 if i in right_frames else 0.1 for i in range(n)]
        out.append(ClassMatches(scores, right, list(range(n)), np.ones(n)))
    return out


def test_resample_weights_are_seeded_counts_of_frames():
    w = resample_weights(8, 50, seed=3)
    assert w.shape == (50, 8) and (w.sum(1) == 8).all() and w.dtype.kind == "i"
    assert (w == resample_weights(8, 50, seed=3)).all()
    assert not (w == resample_weights(8, 50, seed=4)).all()


def test_same_model_twice_differs_by_exactly_zero_on_every_resample():
    w = resample_weights(GOLDEN_FRAMES, 100, seed=0)
    a = map_draws(toy_matches({0, 1, 2}), w)
    assert a.shape == (100,)
    assert (map_draws(toy_matches({0, 1, 2}), w) - a == 0).all()


def test_map_draws_with_all_ones_is_the_plain_map():
    ones = np.ones((1, GOLDEN_FRAMES), int)
    assert map_draws(toy_matches(set(range(8))), ones)[0] == pytest.approx(1.0)
    assert map_draws(toy_matches(set()), ones)[0] == 0.0


def test_comparisons_flag_only_differences_that_hold_in_every_seed_and_the_interval():
    rows = [
        {"round": 0, "strategy": "coco", "seed": "", "frames": 0, "clean_mAP": 0.2},
        {"round": 1, "strategy": "random", "seed": 0, "frames": 2, "clean_mAP": 0.4},
        {"round": 1, "strategy": "random", "seed": 1, "frames": 2, "clean_mAP": 0.4},
        {"round": 1, "strategy": "random", "seed": 2, "frames": 2, "clean_mAP": 0.4},
        {"round": 1, "strategy": "least_confident", "seed": 0, "frames": 2, "clean_mAP": 0.9},
        {"round": 1, "strategy": "least_confident", "seed": 1, "frames": 2, "clean_mAP": 0.9},
        {"round": 1, "strategy": "least_confident", "seed": 2, "frames": 2, "clean_mAP": 0.3},
        {"round": 1, "strategy": "control", "seed": 0, "frames": 2, "clean_mAP": 0.5},
        {"round": 1, "strategy": "control", "seed": 1, "frames": 2, "clean_mAP": 0.5},
        {"round": 1, "strategy": "control", "seed": 2, "frames": 2, "clean_mAP": 0.5},
    ]
    exp = {"strategies": ["random", "least_confident"], "rounds": 1, "control_frames": "random"}
    exp["training"] = {"seeds": SEEDS}
    matches = {
        ("x0-coco", "clean"): toy_matches({0}),
        ("round_1-random", "clean"): toy_matches({0, 1, 2, 3}),
        ("round_1-least_confident", "clean"): toy_matches(set(range(8))),
        ("round_1-control", "clean"): toy_matches({0, 1, 2, 3}),
    }
    boot = {"resamples": 500, "seed": 0, "level": 0.95}
    out = comparisons(exp, boot, rows, matches, ["clean"])
    by = {r["comparison"]: r for r in out}
    lc = by["least_confident - random"]
    assert lc["low"] > 0 and lc["interval_excludes_0"]
    assert not lc["same_sign_all_seeds"] and not lc["convincing"]  # seed 2 went the other way
    assert lc["diff_seed_0"] == 0.5 and lc["diff_seed_2"] == pytest.approx(-0.1)
    ctrl = by["control - random"]
    assert ctrl["point"] == 0 and ctrl["low"] == 0 and ctrl["high"] == 0
    assert not ctrl["interval_excludes_0"] and not ctrl["convincing"]
    rnd = by["random - coco"]
    assert rnd["convincing"] and rnd["low"] > 0
    assert {r["resamples"] for r in out} == {500} and {r["bootstrap_seed"] for r in out} == {0}
    assert {r["frames_golden"] for r in out} == {GOLDEN_FRAMES}
    assert set(by) == {
        "least_confident - random",
        "control - random",
        "random - coco",
        "least_confident - coco",
        "control - coco",
    }


def comparison_rows(pictures=("clean", "damaged"), frames=(20, 40, 60)):
    names = ["disagreement - random", "least_confident - random", "control - random"]
    names += ["random - coco", "control - coco"]
    return [
        {"pictures": p, "frames": f, "comparison": c}
        for p in pictures
        for f in frames
        for c in names
    ]


def test_mark_roles_makes_only_the_final_clean_strategy_minus_random_rows_primary():
    exp = {"strategies": ["random", "least_confident", "disagreement"]}
    out = mark_roles(comparison_rows(), exp, "clean", {"frames": 60, "baseline": "random"})
    assert list(out[0])[0] == "role"
    primary = [r for r in out if r["role"] == "primary"]
    assert out[:3] == primary  # on top
    assert sorted(r["comparison"] for r in primary) == [
        "control - random",
        "disagreement - random",
        "least_confident - random",
    ]
    assert {(r["pictures"], r["frames"]) for r in primary} == {("clean", 60)}
    assert len(out) - 3 == sum(r["role"] == "secondary" for r in out)


def test_mark_roles_stops_if_the_primary_comparison_is_not_there():
    exp = {"strategies": ["random", "least_confident", "disagreement"]}
    with pytest.raises(ValueError, match="primary comparison"):
        mark_roles(comparison_rows(), exp, "clean", {"frames": 80, "baseline": "random"})


# --- sanity check ------------------------------------------------------------------------------


def test_sanity_check_passes_within_tolerance_and_stops_otherwise():
    saved = {"person": {"AP": 0.5, "AP50": 0.7, "AP_small": None}, "all": {"AP": 0.5}}
    close = {"person": {"AP": 0.501, "AP50": 0.7, "AP_small": None}, "all": {"AP": 0.5}}
    rows = sanity_check({("m", "clean"): close}, {("m", "clean"): saved}, 0.002)
    assert all(r["ok"] for r in rows) and len(rows) == 3  # AP_small None on both: not compared
    far = {"person": {"AP": 0.6, "AP50": 0.7, "AP_small": None}, "all": {"AP": 0.5}}
    with pytest.raises(ValueError, match="m, clean"):
        sanity_check({("m", "clean"): far}, {("m", "clean"): saved}, 0.002)


# --- tables ------------------------------------------------------------------------------------


def test_results_table_has_one_row_per_run_and_a_labeled_sam3_column(tmp_path):
    _, exp, runs, _, _ = make_experiment(tmp_path)
    rows = results_table(exp, runs)
    assert len(rows) == 1 + 2 * 3 * len(SEEDS)  # COCO + rounds x (2 strategies + control) x seeds
    coco = rows[0]
    assert (
        coco["strategy"] == "coco"
        and coco["frames"] == 0
        and coco["sam3_valid_mAP_SANITY_ONLY"] is None
    )
    r = next(
        r for r in rows if r["strategy"] == "least_confident" and r["round"] == 2 and r["seed"] == 1
    )
    assert r["frames"] == 4 and r["labels"] == "corrected"
    assert r["clean_mAP"] == pytest.approx(1.0 + 0.01)
    assert r["damaged_mAP"] == pytest.approx(
        fake_evaluate_ap(QUALITY["round_2-least_confident"] - 1) + 0.01
    )
    assert {"clean_AP_person", "clean_AP_bag", "clean_AP50", "clean_AP_small"} <= set(r)
    assert r["sam3_valid_mAP_SANITY_ONLY"] == 0.31


def test_seed_summary_gives_mean_and_range_per_strategy_and_budget(tmp_path):
    _, exp, runs, _, _ = make_experiment(tmp_path)
    out = seed_summary(results_table(exp, runs), exp, ["clean"])
    r = next(r for r in out if r["strategy"] == "random" and r["frames"] == 2)
    base = fake_evaluate_ap(QUALITY["round_1-random"])
    assert r["n_seeds"] == 3 and r["clean_mean"] == pytest.approx(base)
    assert r["clean_min"] == pytest.approx(base - 0.01) and r["clean_max"] == pytest.approx(
        base + 0.01
    )
    zero = [r for r in out if r["frames"] == 0]
    assert {r["strategy"] for r in zero} == {"random", "least_confident", "control"}
    assert {r["n_seeds"] for r in zero} == {1}


def fake_evaluate_ap(quality):
    m = toy_matches(set(range(quality)))
    return round(float(np.mean([c.ap(np.ones(GOLDEN_FRAMES)) for c in m])), 4)


def test_labeling_cost_counts_shared_and_reused_frames_for_each_strategy(tmp_path):
    _, exp, runs, _, _ = make_experiment(tmp_path)
    rows = labeling_cost(exp, runs)
    by = {(r["round"], r["strategy"]): r for r in rows}
    assert by[1, "random"]["minutes"] == 4.0 and by[1, "least_confident"]["minutes"] == 5.0
    assert by[1, "random"]["shared_frames"] == 1 and by[1, "least_confident"]["shared_frames"] == 1
    assert (
        by[2, "least_confident"]["minutes"] == 6.0
        and by[2, "least_confident"]["reused_frames"] == 1
    )
    assert by[2, "random"]["minutes_cumulative"] == 6.0
    assert by[2, "least_confident"]["minutes_cumulative"] == 11.0
    assert by[2, "least_confident"]["frames_cumulative"] == 4
    assert by[1, "human (all jobs)"]["minutes"] == 7.0
    assert by[2, "human (all jobs)"]["minutes_cumulative"] == 13.0
    assert by[1, "control"]["minutes"] == 0.0  # raw SAM 3 labels: no human time


def test_labeling_cost_stops_if_the_frame_log_and_the_round_total_disagree(tmp_path):
    _, exp, runs, _, _ = make_experiment(tmp_path)
    write_json(runs / "round_1/labeling_time.json", {"human_minutes": 99.0})
    with pytest.raises(ValueError, match="round_1"):
        labeling_cost(exp, runs)


def test_edit_counts_against_sam3_drafts():
    drafts = [("person", [0, 0, 10, 10]), ("person", [50, 50, 20, 20]), ("bag", [300, 300, 9, 9])]
    drafts.append(("person", [0, 0, 100, 100]))
    corrected = [("person", [0, 0, 10, 10]), ("bag", [50, 50, 20, 20]), ("person", [0, 0, 80, 80])]
    corrected.append(("bag", [600, 600, 5, 5]))
    e = edit_counts(drafts, corrected, match_iou=0.5, resized_below=0.9)
    assert e == {"drafts": 4, "kept": 2, "resized": 1, "relabeled": 1, "deleted": 1, "added": 1}


def test_edit_counts_match_each_box_once():
    e = edit_counts([("person", [0, 0, 10, 10])], [("person", [0, 0, 10, 10])] * 2, 0.5, 0.9)
    assert e["kept"] == 1 and e["added"] == 1


def test_pick_stats_describe_each_strategys_frames_and_edits(tmp_path):
    _, exp, runs, _, _ = make_experiment(tmp_path)
    frames, summary = pick_stats(
        exp, {"small_area": 1024, "edits": {"match_iou": 0.5, "resized_below": 0.9}}, runs
    )
    assert len(frames) == 8
    by = {(r["round"], r["strategy"]): r for r in summary}
    r1 = by[1, "least_confident"]  # frames 2 and 3
    assert r1["frames"] == 2 and r1["boxes"] == 1 and r1["empty_frames"] == 1
    assert r1["boxes_person"] == 1 and r1["boxes_bag"] == 0
    assert r1["deleted"] == 1 and r1["resized"] == 1 and r1["sites"] == "bus:1;school:1"
    r1 = by[1, "random"]  # frames 1 and 2: 3 boxes, two small (10x10 and 20x20)
    assert r1["small_share"] == pytest.approx(2 / 3, abs=1e-4) and r1["relabeled"] == 1
    r2 = by[2, "least_confident"]  # frame 1 reused, frame 6
    assert r2["reused_frames"] == 1 and r2["added"] == 1 and r2["minutes_per_frame"] == 3.0
    assert by[2, "random"]["added"] == 1  # frame 5 had no draft


# --- end to end --------------------------------------------------------------------------------


def test_run_analysis_writes_every_table_and_records_the_bootstrap(tmp_path):
    cfg, exp, runs, data, gt_path = make_experiment(tmp_path)
    write_detections(exp, runs, gt_path)
    out = run_analysis(cfg, data, runs, evaluate_fn=fake_evaluate, plot=False)
    folder = runs / "analysis"
    for name in (
        "results.csv",
        "seeds_summary.csv",
        "bootstrap.csv",
        "labeling_cost.csv",
        "picks_frames.csv",
        "picks_summary.csv",
        "sanity.csv",
        "analysis.json",
    ):
        assert (folder / name).exists(), name
    info = json.loads((folder / "analysis.json").read_text())
    assert info["bootstrap"] == {"resamples": 300, "seed": 0, "level": 0.95}
    assert info["golden_frames"] == GOLDEN_FRAMES and "git_commit" in info
    with open(folder / "bootstrap.csv", newline="") as f:
        boot = list(csv.DictReader(f))
    assert {r["resamples"] for r in boot} == {"300"}
    assert len(boot) == 2 * 2 * 5  # pictures x rounds x comparisons
    assert out["comparisons"] == len(boot)
    assert [r["role"] for r in boot[:2]] == ["primary", "primary"]
    assert {r["role"] for r in boot[2:]} == {"secondary"}
    assert {(r["pictures"], r["frames"]) for r in boot[:2]} == {("clean", "4")}
    assert {r["comparison"] for r in boot[:2]} == {"least_confident - random", "control - random"}
    assert len(info["primary_results"]) == 2 and out["primary"] == info["primary_results"]
    assert info["primary_comparison"] == {"frames": 4, "baseline": "random", "pictures": "clean"}


def test_run_analysis_stops_when_redone_detections_do_not_reproduce_a_run(tmp_path):
    cfg, exp, runs, data, gt_path = make_experiment(tmp_path)
    write_detections(exp, runs, gt_path)
    gt = json.loads(gt_path.read_text())
    ids = [i["id"] for i in gt["images"]]
    path = detections_path(runs, "round_2-random", "clean")
    write_json(path, {"results": fake_results(1, ids, [1, 2])})  # not what was scored
    with pytest.raises(ValueError, match="round_2-random, clean"):
        run_analysis(cfg, data, runs, evaluate_fn=fake_evaluate, plot=False)
    assert (runs / "analysis/sanity.csv").exists()  # written before stopping, to look at


def test_run_analysis_stops_when_a_detections_file_is_missing(tmp_path):
    cfg, exp, runs, data, gt_path = make_experiment(tmp_path)
    write_detections(exp, runs, gt_path)
    detections_path(runs, "x0-coco", "damaged").unlink()
    with pytest.raises(FileNotFoundError, match="x0-coco__damaged"):
        run_analysis(cfg, data, runs, evaluate_fn=fake_evaluate, plot=False)


def test_run_analysis_stops_if_golden_a_changed_since_the_runs(tmp_path):
    cfg, exp, runs, data, gt_path = make_experiment(tmp_path)
    write_detections(exp, runs, gt_path)
    gt_path.write_text(gt_path.read_text() + " ")
    with pytest.raises(ValueError, match="golden A changed"):
        run_analysis(cfg, data, runs, evaluate_fn=fake_evaluate, plot=False)


def test_figures_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    cfg, exp, runs, data, gt_path = make_experiment(tmp_path)
    write_detections(exp, runs, gt_path)
    run_analysis(cfg, data, runs, evaluate_fn=fake_evaluate, plot=True)
    for name in (
        "map_vs_frames_clean.png",
        "map_vs_frames_damaged.png",
        "map_vs_minutes_clean.png",
        "per_class_ap_final_clean.png",
    ):
        assert (runs / "analysis/figures" / name).stat().st_size > 1000, name


# --- re-predicting golden A ----------------------------------------------------------------------


def test_model_list_is_coco_and_every_seed0_model():
    exp = {"strategies": ["random", "least_confident"], "rounds": 2, "checkpoint_file": "w.pth"}
    exp["training"] = {"seeds": [0, 1]}
    models = model_list(exp, Path("R"))
    assert [m["model"] for m in models] == [
        "x0-coco",
        "round_1-random",
        "round_1-least_confident",
        "round_1-control",
        "round_2-random",
        "round_2-least_confident",
        "round_2-control",
    ]
    assert models[0]["checkpoint"] is None
    assert models[4]["checkpoint"] == Path("R/round_2/random/seed_0/w.pth")


def test_predict_golden_saves_each_pictures_detections_once(tmp_path):
    cfg, exp, runs, data, _ = make_experiment(tmp_path)
    for m in model_list(exp, runs)[1:]:
        m["checkpoint"].write_bytes(b"w")
    loaded = []

    def load(size, checkpoint):
        loaded.append(checkpoint)
        return FakeModel(QUALITY["x0-coco"] if checkpoint is None else 5)

    def read(path):  # BGR, like cv2: the image number in the red channel of the first pixel
        img = np.zeros((2, 2, 3), np.uint8)
        img[0, 0, 2] = path.read_bytes()[0]
        return img

    def damage(bgr, name):
        out = bgr.copy()
        out[0, 0, 1] = 1  # FakeModel finds nothing on damaged pictures
        return out

    local = tmp_path / "local"
    paths = predict_golden(cfg, data, runs, local, load_fn=load, read=read, damage_fn=damage)
    assert len(paths) == 2 * 7 and len(loaded) == 7
    clean = json.loads(detections_path(runs, "x0-coco", "clean").read_text())
    assert clean["threshold"] == 0.001 and clean["pictures"] == "clean"
    cats = {r["category_id"] for r in clean["results"]}
    assert cats == {1, 2}  # briefcase scored as bag (rename); bus dropped
    assert sum(r["score"] == 0.9 for r in clean["results"]) == 2 * QUALITY["x0-coco"]
    damaged = json.loads(detections_path(runs, "x0-coco", "damaged").read_text())
    assert not any(r["score"] == 0.9 for r in damaged["results"])
    predict_golden(cfg, data, runs, local, load_fn=load, read=read, damage_fn=damage)
    assert len(loaded) == 7  # nothing redone


def test_predict_golden_stops_before_predicting_if_a_seed0_model_is_missing(tmp_path):
    cfg, exp, runs, data, _ = make_experiment(tmp_path)

    def load(size, checkpoint):
        raise AssertionError("no model may load")

    with pytest.raises(FileNotFoundError, match="last_ema.pth"):
        predict_golden(cfg, data, runs, tmp_path / "local", load_fn=load, read=None, damage_fn=None)
