"""Active-learning rounds on toy data: frozen pool, selection + CVAT export, import + train + score.

Fakes stand in for RF-DETR (predict, train) and golden A scoring: CPU only, no downloads.
"""

import csv
import hashlib
import json
import shutil
import zlib
from pathlib import Path

import pytest
import yaml

from perception.active_learning.rounds import (
    CONTROL,
    round_dir,
    run_dir,
    select_round,
    site_of,
    train_round,
)
from perception.labeling.sam3_labels import REPO

AL = yaml.safe_load((REPO / "configs/active_learning/al_v1.yaml").read_text())
SITES = ["school", "school", "school", "bus", "bus", "hospital"]
CLIPS = [f"2018-03-0{i + 1}.14-00-00.14-05-00.{s}.G{i}" for i, s in enumerate(SITES)]
VALID = ["2018-03-09.14-00-00.14-05-00.school.G9"]
TRIAL_FRAME = f"{CLIPS[0]}/00000.jpg"
MODEL_STRATEGIES = ["least_confident", "disagreement"]


class FakePredict:
    """Scores depend on the frame and the model, so each model ranks frames its own way."""

    def __init__(self):
        self.calls = []

    def __call__(self, checkpoint, image_dir, frames, cfg, cache):
        self.calls.append(checkpoint)
        key = str(checkpoint)
        out = {}
        for f in frames:
            score = zlib.crc32(f"{key}{f}".encode()) % 1000 / 1000
            out[f] = {"boxes": [[1, 2, 11, 22]], "scores": [score], "labels": ["person"]}
        return out


class FakeTrain:
    """Writes what RF-DETR would (metrics.csv, last_ema.pth); remembers each run's settings."""

    def __init__(self):
        self.calls = []

    def __call__(self, config, data_root, seed, out_dir):
        cfg = yaml.safe_load(Path(config).read_text())
        train = json.loads(
            (data_root / cfg["dataset"] / "train/_annotations.coco.json").read_text()
        )
        self.calls.append({"cfg": cfg, "seed": seed, "train": train, "out": out_dir})
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.csv").write_text("epoch,val/mAP_50_95\n0,0.1\n")
        (out_dir / "last_ema.pth").write_bytes(b"weights")


class FakeCompare:
    def __init__(self):
        self.checkpoints, self.datasets = [], []

    def __call__(self, size, dataset_dir, out, checkpoint=None, split="valid", rename=None):
        self.checkpoints.append(checkpoint)
        self.datasets.append(Path(dataset_dir))
        result = {"fine_tuned": {"clean": {"all": {"AP": 0.4}}}}
        Path(out).write_text(json.dumps(result))
        return result


@pytest.fixture
def setup(tmp_path, make_sam3_archive, make_golden_a):
    """Drive with SAM 3 archives (6 train clips x 3 frames, 1 valid clip), the trial's run.json."""
    data = tmp_path / "drive/data"
    make_golden_a(data)
    backup = data / "labels/sam3_v"
    for clip in CLIPS:
        make_sam3_archive(backup, "train", clip, n_frames=3)
    for clip in VALID:
        make_sam3_archive(backup, "valid", clip, n_frames=3)
    (tmp_path / "train.txt").write_text("\n".join(CLIPS) + "\n")
    (tmp_path / "valid.txt").write_text("\n".join(VALID) + "\n")
    cfg = AL | {"pseudo_labels": "labels/sam3_v", "frames_per_round": 2}
    cfg |= {"train_clips": str(tmp_path / "train.txt"), "valid_clips": str(tmp_path / "valid.txt")}
    cfg["training"] = AL["training"] | {"freeze_encoder": False, "epochs": 2}
    config = tmp_path / "al.yaml"
    config.write_text(yaml.safe_dump(cfg))
    runs = tmp_path / "drive/runs/al-v1"
    (runs / "trial").mkdir(parents=True)
    (runs / "trial/run.json").write_text(json.dumps({"frames": [TRIAL_FRAME]}))
    return {
        "config": config,
        "cfg": cfg,
        "local": tmp_path / "local",
        "data": data,
        "backup": backup,
        "runs": runs,
    }


def select(s, k, predict=None):
    return select_round(s["config"], k, s["local"], s["data"], s["runs"], predict or FakePredict())


def train(s, k, fake_train=None, compare=None):
    fake_train, compare = fake_train or FakeTrain(), compare or FakeCompare()
    return train_round(s["config"], k, s["local"], s["data"], s["runs"], fake_train, compare)


def label(s, k, minutes="10"):
    """What Nour does between (d) and (e): each job's CVAT export saved, minutes filled in."""
    cvat = round_dir(s["runs"], k) / "cvat"
    for job in (p.parent for p in cvat.glob("*/prelabels_coco.json")):
        shutil.copyfile(job / "prelabels_coco.json", job / "corrected_coco.json")
    path = cvat / "timing_log.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["minutes"] = minutes
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def picks(s, k):
    with open(round_dir(s["runs"], k) / "picks.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_site_is_read_from_the_clip_name():
    assert site_of("2018-03-05.14-00-00.14-05-00.school.G421") == "school"
    assert site_of(f"{CLIPS[3]}/00150.jpg") == "bus"


# --- (d) selection ---------------------------------------------------------------------------


def test_round_1_freezes_the_pool_without_the_trial_frames_and_counts_each_site(setup):
    select(setup, 1)
    pool = (setup["runs"] / "pool/frames.txt").read_text().split()
    assert len(pool) == 6 * 3 - 1 and TRIAL_FRAME not in pool
    info = json.loads((setup["runs"] / "pool/pool.json").read_text())
    assert info["trial_frames_excluded"] == [TRIAL_FRAME]
    assert info["by_site"] == {
        "bus": {"clips": 2, "frames": 6},
        "hospital": {"clips": 1, "frames": 3},
        "school": {"clips": 3, "frames": 8},
    }
    assert info["frames"] == 17 and info["clips"] == 6 and info["missing_clips"] == []
    sha = hashlib.sha256((setup["backup"] / "config.json").read_bytes()).hexdigest()
    assert info["sam3_config_sha256"] == sha
    run = json.loads((round_dir(setup["runs"], 1) / "run.json").read_text())
    assert run["inputs"]["sam3_config_sha256"] == sha
    assert run["inputs"]["pool"]["trial_frames_excluded"] == [TRIAL_FRAME]


def test_round_1_stops_without_the_recipe_trial(setup):
    (setup["runs"] / "trial/run.json").unlink()
    with pytest.raises(FileNotFoundError, match="recipe trial"):
        select(setup, 1)


def test_round_1_picks_n_frames_per_strategy_one_per_clip_with_one_coco_pass(setup):
    predict = FakePredict()
    select(setup, 1, predict)
    assert predict.calls == [None]  # plain COCO, shared by least_confident and disagreement
    rows = picks(setup, 1)
    for name in AL["strategies"]:
        mine = [r for r in rows if r["strategy"] == name]
        assert len(mine) == 2 and len({r["clip"] for r in mine}) == 2
    run = json.loads((round_dir(setup["runs"], 1) / "run.json").read_text())
    assert run["inputs"]["selectors"] == {
        "random": None,
        "least_confident": "coco",
        "disagreement": "coco",
    }
    assert (round_dir(setup["runs"], 1) / "cvat/manifest.csv").exists()


def test_selection_is_never_redone_once_saved(setup):
    select(setup, 1)
    before = picks(setup, 1)
    predict = FakePredict()
    select(setup, 1, predict)
    assert predict.calls == [] and picks(setup, 1) == before


def test_round_2_stops_until_round_1_is_trained(setup):
    select(setup, 1)
    with pytest.raises(FileNotFoundError, match="round 1"):
        select(setup, 2)


# --- (e) import, train, score ----------------------------------------------------------------


def test_training_stops_until_the_cvat_exports_are_saved(setup):
    select(setup, 1)
    with pytest.raises(FileNotFoundError, match="corrected_coco.json"):
        train(setup, 1)


def test_training_stops_until_freezing_and_epochs_are_set(setup):
    cfg = setup["cfg"] | {"training": setup["cfg"]["training"] | {"epochs": None}}
    setup["config"].write_text(yaml.safe_dump(cfg))
    select(setup, 1)
    label(setup, 1)
    with pytest.raises(ValueError, match="recipe trial"):
        train(setup, 1)


def test_round_1_trains_every_strategy_and_the_control_with_every_seed(setup):
    select(setup, 1)
    label(setup, 1)
    fake = FakeTrain()
    train(setup, 1, fake)
    names = [*AL["strategies"], CONTROL]
    seeds = AL["training"]["seeds"]
    assert seeds == [0, 1, 2]
    # seed 0 of everything first: those are the models the next round needs
    assert [(c["seed"], c["cfg"]["name"]) for c in fake.calls] == [
        (s, f"al-v1-r1-{n}") for s in seeds for n in names
    ]
    for c in fake.calls:
        assert c["cfg"]["model_options"] == {"freeze_encoder": False}  # always from COCO
        assert c["cfg"]["coco_start"] == {} and c["cfg"]["train"]["epochs"] == 2
        assert (
            c["cfg"]["train"]["eval_interval"] == 2
        )  # eval_every null: SAM 3 valid at the end only
        assert c["cfg"]["model"] == "medium"
        assert [x["name"] for x in c["train"]["categories"]] == AL["classes"]
        assert len(c["train"]["images"]) == 2
    for n in names:
        for s in seeds:
            run = json.loads((run_dir(setup["runs"], 1, n, s) / "run.json").read_text())
            assert run["strategy"] == n and run["round"] == 1 and run["seed"] == s
            assert len(run["frames"]) == 2 and run["frames_labeled"] == 2
            assert run["selector"] == (n in MODEL_STRATEGIES and s == 0)
            assert run["labels"] == ("sam3_raw" if n == CONTROL else "corrected")
            assert run["sam3_config_sha256"] and run["scores"]
            kept = (run_dir(setup["runs"], 1, n, s) / "last_ema.pth").exists()
            assert kept == (s == 0)


def test_the_control_trains_on_the_random_frames_with_raw_sam3_labels(setup):
    select(setup, 1)
    label(setup, 1)
    fake = FakeTrain()
    train(setup, 1, fake)
    by_name = {c["cfg"]["name"]: c for c in fake.calls if c["seed"] == 0}
    control, rand = by_name[f"al-v1-r1-{CONTROL}"], by_name["al-v1-r1-random"]
    names = sorted(i["file_name"] for i in control["train"]["images"])
    assert names == sorted(i["file_name"] for i in rand["train"]["images"])
    assert all("score" in a for a in control["train"]["annotations"])  # SAM 3's own boxes
    assert all("score" not in a for a in rand["train"]["annotations"])  # corrected in CVAT


def test_finished_runs_are_skipped_after_a_disconnect(setup):
    select(setup, 1)
    label(setup, 1)
    train(setup, 1)
    (run_dir(setup["runs"], 1, "disagreement", 2) / "run.json").unlink()
    again = FakeTrain()
    train(setup, 1, again)
    assert [(c["cfg"]["name"], c["seed"]) for c in again.calls] == [("al-v1-r1-disagreement", 2)]


def test_round_2_selects_with_each_strategy_own_model_and_trains_on_both_rounds(setup):
    select(setup, 1)
    label(setup, 1)
    train(setup, 1)
    predict = FakePredict()
    select(setup, 2, predict)
    want = [run_dir(setup["runs"], 1, n, 0) / "last_ema.pth" for n in MODEL_STRATEGIES]
    assert predict.calls == want
    r1, r2 = picks(setup, 1), picks(setup, 2)
    for name in AL["strategies"]:
        before = {r["frame"] for r in r1 if r["strategy"] == name}
        assert not before & {r["frame"] for r in r2 if r["strategy"] == name}
    label(setup, 2)
    fake, compare = FakeTrain(), FakeCompare()
    train(setup, 2, fake, compare)
    for c in fake.calls:
        assert len(c["train"]["images"]) == 4  # rounds 1 + 2
        assert c["cfg"]["model_options"] == {"freeze_encoder": False}  # from COCO, not round 1
    run = json.loads((run_dir(setup["runs"], 2, "random", 0) / "run.json").read_text())
    assert run["frames_labeled"] == 4 and run["round"] == 2


def test_eval_every_sets_how_often_sam3_valid_is_scored(setup):
    cfg = setup["cfg"] | {"training": setup["cfg"]["training"] | {"epochs": 4, "eval_every": 2}}
    setup["config"].write_text(yaml.safe_dump(cfg))
    select(setup, 1)
    label(setup, 1)
    fake = FakeTrain()
    train(setup, 1, fake)
    assert {c["cfg"]["train"]["eval_interval"] for c in fake.calls} == {2}


@pytest.mark.parametrize("every", [0, 3])
def test_eval_every_must_divide_into_the_run(setup, every):
    cfg = setup["cfg"] | {"training": setup["cfg"]["training"] | {"eval_every": every}}
    setup["config"].write_text(yaml.safe_dump(cfg))
    select(setup, 1)
    label(setup, 1)
    with pytest.raises(ValueError, match="eval_every"):
        train(setup, 1)


def clips_of(rows, name):
    return {r["clip"] for r in rows if r["strategy"] == name}


def round_2_with(setup, **change):
    cfg = setup["cfg"] | change
    setup["config"].write_text(yaml.safe_dump(cfg))
    select(setup, 1)
    label(setup, 1)
    train(setup, 1)
    return select(setup, 2)


def test_clip_once_experiment_never_gives_a_strategy_a_clip_it_used_before(setup):
    assert AL["clip_once"] == "experiment"  # the experiment's setting
    run = round_2_with(setup, clip_once="experiment")
    r1, r2 = picks(setup, 1), picks(setup, 2)
    for name in AL["strategies"]:
        assert not clips_of(r1, name) & clips_of(r2, name)
    assert run["inputs"]["clip_once"] == "experiment"
    assert run["inputs"]["clips_used_before"] == {name: 2 for name in AL["strategies"]}


def test_clip_once_defaults_to_experiment_when_the_config_has_no_value(setup):
    cfg = {k: v for k, v in setup["cfg"].items() if k != "clip_once"}
    setup["config"].write_text(yaml.safe_dump(cfg))
    select(setup, 1)
    label(setup, 1)
    train(setup, 1)
    assert select(setup, 2)["inputs"]["clip_once"] == "experiment"


def test_clip_once_lets_another_strategy_pick_a_clip_used_by_a_different_one(setup):
    # 6 clips, 3 per strategy per round: each strategy has exactly 3 clips left for round 2.
    run_2 = round_2_with(setup, clip_once="experiment", frames_per_round=3)
    r1, r2 = picks(setup, 1), picks(setup, 2)
    for name in AL["strategies"]:
        assert clips_of(r2, name) == set(CLIPS) - clips_of(r1, name)
    assert run_2["inputs"]["clip_once"] == "experiment"


def test_clip_once_experiment_stops_when_a_strategy_runs_out_of_new_clips(setup):
    # 6 clips, 4 per round: only 2 new clips are left for round 2.
    with pytest.raises(ValueError, match="clip_once"):
        round_2_with(setup, clip_once="experiment", frames_per_round=4)


def test_clip_once_round_lets_a_clip_come_back_in_a_later_round(setup):
    run = round_2_with(setup, clip_once="round", frames_per_round=4)
    r1, r2 = picks(setup, 1), picks(setup, 2)
    for name in AL["strategies"]:
        assert len(clips_of(r2, name)) == 4  # still 1 frame per clip within the round
        assert clips_of(r1, name) & clips_of(r2, name)  # only 6 clips: some must come back
    assert run["inputs"]["clip_once"] == "round"


def test_clip_once_must_be_experiment_or_round(setup):
    setup["config"].write_text(yaml.safe_dump(setup["cfg"] | {"clip_once": "never"}))
    with pytest.raises(ValueError, match="clip_once"):
        select(setup, 1)


class ReusePredict(FakePredict):
    """least_confident's most uncertain frames (score 0.5) are `target`; all others are sure."""

    def __init__(self, target):
        super().__init__()
        self.target = set(target)

    def __call__(self, checkpoint, image_dir, frames, cfg, cache):
        self.calls.append(checkpoint)
        score = {f: 0.5 if f in self.target else 0.99 for f in frames}
        return {
            f: {"boxes": [[1, 2, 11, 22]], "scores": [score[f]], "labels": ["person"]}
            for f in frames
        }


def test_a_frame_reused_in_a_later_round_costs_its_original_minutes(setup):
    select(setup, 1)
    label(setup, 1, minutes="10")  # 2 frames per job in round 1: 5 minutes each
    train(setup, 1)
    r1 = picks(setup, 1)
    lc_before = {r["frame"] for r in r1 if r["strategy"] == "least_confident"}
    target = [r["frame"] for r in r1 if r["strategy"] == "random" and r["frame"] not in lc_before]
    assert target  # the toy data has random frames least_confident did not pick
    select(setup, 2, ReusePredict(target))
    reused = [r for r in picks(setup, 2) if r["job"] == "reused"]
    assert set(target) <= {r["frame"] for r in reused if r["strategy"] == "least_confident"}
    label(setup, 2, minutes="6")
    train(setup, 2)

    out = round_dir(setup["runs"], 2)
    with open(out / "labeling_time.csv", newline="") as f:
        log = {r["frame"]: r for r in csv.DictReader(f)}
    for frame in target:
        assert log[frame]["job"] == "reused" and log[frame]["reused_from_round"] == "1"
        assert float(log[frame]["minutes"]) == 5.0
    times = json.loads((out / "labeling_time.json").read_text())
    lc = [r for r in picks(setup, 2) if r["strategy"] == "least_confident"]
    assert times["strategy_minutes"]["least_confident"] == sum(
        float(log[r["frame"]]["minutes"]) for r in lc
    )
    assert set(target) <= set(times["reused_frames"]["least_confident"])


def test_archives_are_copied_once_and_then_read_only_from_the_local_disk(setup, make_sam3_archive):
    make_sam3_archive(setup["backup"], "test", "2018-03-10.14-00-00.14-05-00.bus.G7")
    select(setup, 1)
    archives = setup["local"] / "archives/labels/sam3_v"
    names = sorted(p.name for p in archives.iterdir())
    assert names == sorted([f"{c}.tar" for c in CLIPS + VALID] + ["config.json"])  # no test clip
    for tar in setup["backup"].glob("*.tar"):  # Drive's archives gone: training must not need them
        tar.unlink()
    label(setup, 1)
    train(setup, 1)
    assert (run_dir(setup["runs"], 1, "random", 0) / "run.json").exists()


def test_golden_a_is_scored_from_its_local_copy(setup):
    select(setup, 1)
    label(setup, 1)
    compare = FakeCompare()
    train(setup, 1, compare=compare)
    golden = yaml.safe_load((REPO / AL["golden"]).read_text())
    assert set(compare.datasets) == {setup["local"] / golden["dataset"]}
    assert len(compare.datasets) == 4 * 3  # every run, from the same local copy


def test_real_selection_and_training_need_a_gpu_first(setup, monkeypatch):
    import perception.active_learning.rounds as rounds_module

    def no_gpu():
        raise RuntimeError("no GPU")

    monkeypatch.setattr(rounds_module, "require_gpu", no_gpu)
    s = setup
    with pytest.raises(RuntimeError, match="no GPU"):
        select_round(s["config"], 1, s["local"], s["data"], s["runs"])  # real RF-DETR predictions
    assert not s["local"].exists()
    with pytest.raises(RuntimeError, match="no GPU"):
        train_round(s["config"], 1, s["local"], s["data"], s["runs"])  # real training
