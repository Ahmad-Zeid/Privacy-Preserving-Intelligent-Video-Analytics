"""Active-learning rounds: (d) select + CVAT export, (e) import + train + score (P2).

    from perception.active_learning.rounds import select_round, train_round
    RUNS = f"{DRIVE}/runs/al-v1"
    select_round(CONFIG, k, local="/content/data", data_root=f"{DRIVE}/data", runs=RUNS)
    # ... correct the CVAT jobs, save each export and the minutes ...
    train_round(CONFIG, k, local="/content/data", data_root=f"{DRIVE}/data", runs=RUNS)

Design (agreed, configs/active_learning/al_v1.yaml):
- Pool: SAM 3's training frames, frozen at round 1 (runs/pool/frames.txt) without the recipe trial's
  frames, so no strategy can pick a frame that helped choose the recipe.
- Each strategy has its own chain: in round k it picks with its own round k-1 model (seed 0;
  round 1: plain COCO; random uses no model). N frames per strategy per round, 1 per clip; never
  a frame it picked before, and with `clip_once: experiment` (default) never a clip it used in an
  earlier round (other strategies may still pick that clip). A frame two strategies pick is
  labeled once; a frame labeled in an earlier round is reused, not labeled again.
- Training: every strategy on its corrected frames so far (N, 2N, 3N), and the control (the random
  frames with raw SAM 3 labels), each with every seed of `training.seeds`. Always from plain COCO,
  one fixed recipe; final weights = last_ema.pth. Each model is scored on golden A.

Drive layout under `runs` (one folder per experiment name):
    pool/frames.txt, pool/pool.json                     the frozen pool and its counts per site
    round_k/picks.csv, run.json, predictions/*.json     selection
    round_k/cvat/<job>/images.zip, prelabels_coco.json  to import into CVAT
    round_k/cvat/<job>/corrected_coco.json              YOUR CVAT export (instances_default.json)
    round_k/cvat/timing_log.csv                         YOUR active minutes per job
    round_k/corrections.json, labeling_time.csv/.json   written by train_round; a reused frame
                                                        keeps its original minutes
    round_k/<strategy or control>/seed_s/   run.json, scores.json, metrics.csv (+ last_ema.pth)
SAM 3's train and valid archives are copied from Drive to <local>/archives/ once per Colab session
and only read there. Training runs on the local disk too; a finished run is never redone.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from perception.active_learning.archive import config_sha256, extract, local_archives, unpack
from perception.active_learning.checks import require_gpu
from perception.active_learning.cvat import export_round, import_round
from perception.active_learning.labels import as_frames, merge_classes
from perception.active_learning.pool import clip_of, load_pool
from perception.active_learning.score_golden import score_golden
from perception.active_learning.select import REUSED, combine, jobs, pick, write_round
from perception.active_learning.strategies import disagreement, least_confident, random_scores
from perception.active_learning.timelog import (
    frame_minutes,
    read_frame_log,
    read_log,
    strategy_minutes,
    write_frame_log,
)
from perception.active_learning.trial import valid_sample, write_split
from perception.detector.train import git_commit
from perception.labeling.sam3_labels import REPO

CONTROL = "control"
MODEL_STRATEGIES = ("least_confident", "disagreement")
CORRECTED = "corrected_coco.json"


# --- paths and small readers -----------------------------------------------------------------


def round_dir(runs: str | Path, k: int) -> Path:
    return Path(runs) / f"round_{k}"


def run_dir(runs: str | Path, k: int, name: str, seed: int) -> Path:
    return round_dir(runs, k) / name / f"seed_{seed}"


def site_of(name: str) -> str:
    """2018-03-05.14-00-00.14-05-00.school.G421[/00150.jpg] -> school (MEVA's clip names)."""
    parts = name.split("/")[0].split(".")
    return parts[3] if len(parts) >= 5 else "unknown"


def finished(folder: Path) -> bool:
    """A run is done once its run.json holds golden A scores (written last)."""
    try:
        return "scores" in json.loads((folder / "run.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def read_picks(folder: Path) -> list[dict[str, Any]]:
    with open(folder / "picks.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r | {"rank": int(r["rank"]), "score": float(r["score"])} for r in rows]


def earlier_picks(runs: str | Path, k: int) -> list[dict[str, Any]]:
    """The picks of rounds 1..k-1; stops if one was never selected."""
    rows = []
    for j in range(1, k):
        if not (round_dir(runs, j) / "picks.csv").exists():
            raise FileNotFoundError(f"round {j} was never selected: run section (d) for round {j}")
        rows += [r | {"round": j} for r in read_picks(round_dir(runs, j))]
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cfg(config: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(config).read_text())


def check_round(cfg: dict[str, Any], k: int) -> None:
    if not 1 <= k <= cfg["rounds"]:
        raise ValueError(f"round {k}: the experiment has rounds 1..{cfg['rounds']}")


CLIP_ONCE = ("experiment", "round")


def clip_once(cfg: dict[str, Any]) -> str:
    """How often a strategy may use a clip: once in the experiment (default) or once a round."""
    value = cfg.get("clip_once", "experiment")
    if value not in CLIP_ONCE:
        raise ValueError(f"clip_once must be one of {CLIP_ONCE}, got {value!r}")
    return value


def ensure_labels(cfg: dict[str, Any], local: Path, backup: Path, split: str) -> Path:
    """SAM 3's labels of a split (no pictures) on the local disk, unpacked once per session."""
    labels = local / cfg["pseudo_labels"]
    if not (labels / split / "_annotations.coco.json").exists():
        clips = (REPO / cfg[f"{split}_clips"]).read_text().split()
        print(f"Reading SAM 3 {split} labels from {backup} (a few minutes)")
        unpack(backup, labels, split, clips, images=False)
    return labels


def merged(cfg: dict[str, Any], labels: Path, split: str) -> dict[str, Any]:
    """SAM 3's labels of a split in the config's 4 classes."""
    coco = json.loads((labels / split / "_annotations.coco.json").read_text())
    return merge_classes(coco, cfg["classes"], cfg["merge"])


# --- the pool ----------------------------------------------------------------------------------


def by_site(frames: list[str]) -> dict[str, dict[str, int]]:
    clips: dict[str, set[str]] = defaultdict(set)
    count: Counter[str] = Counter()
    for f in frames:
        clips[site_of(f)].add(clip_of(f))
        count[site_of(f)] += 1
    return {s: {"clips": len(clips[s]), "frames": count[s]} for s in sorted(clips)}


def freeze_pool(
    cfg: dict[str, Any], local: Path, backup: Path, runs: Path, k: int
) -> tuple[list[str], dict[str, Any]]:
    """Round 1: build and save the pool (minus the trial's frames). Later rounds: read it back."""
    folder = runs / "pool"
    sha = config_sha256(backup)
    if (folder / "pool.json").exists():
        info = json.loads((folder / "pool.json").read_text())
        if info["sam3_config_sha256"] != sha:
            raise ValueError(
                f"{backup}/config.json changed since the pool was frozen: the SAM 3 labels are "
                "not the ones this experiment started with. Use a new experiment `name`."
            )
        return (folder / "frames.txt").read_text().split(), info
    if k != 1:
        raise FileNotFoundError(f"no frozen pool in {folder}: run section (d) for round 1 first")
    trial_run = runs / "trial/run.json"
    if not trial_run.exists():
        raise FileNotFoundError(
            f"{trial_run} is missing: run the recipe trial (section c) before round 1, so its "
            "frames can be kept out of the pool"
        )
    trial_frames = sorted(json.loads(trial_run.read_text())["frames"])
    pool, _ = load_pool(cfg, local, exclude=trial_frames)
    clips = (REPO / cfg["train_clips"]).read_text().split()
    info = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    info |= {"sam3_config_sha256": sha, "pool_every": cfg["pool_every"]}
    info |= {"frames": len(pool), "clips": len({clip_of(f) for f in pool})}
    info |= {"by_site": by_site(pool), "trial_frames_excluded": trial_frames}
    info["missing_clips"] = [c for c in clips if not (backup / f"{c}.tar").exists()]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "frames.txt").write_text("\n".join(pool) + "\n")
    (folder / "pool.json").write_text(json.dumps(info, indent=2) + "\n")
    return pool, info


# --- (d) selection + CVAT export -------------------------------------------------------------


def selector(cfg: dict[str, Any], runs: Path, k: int, name: str) -> Path | None:
    """The model a strategy picks with: its own round k-1 model (first seed); None = plain COCO."""
    if k == 1:
        return None
    path = run_dir(runs, k - 1, name, cfg["training"]["seeds"][0]) / cfg["checkpoint_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: train round {k - 1} first (section e for round {k - 1}); "
            f"{name} picks round {k}'s frames with it"
        )
    return path


def select_round(
    config: str | Path,
    k: int,
    local: str | Path,
    data_root: str | Path,
    runs: str | Path,
    predict_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pick round k's frames for every strategy and write the CVAT jobs. Never re-picks a round."""
    if predict_fn is None:
        require_gpu()  # before anything is copied: RF-DETR never runs on a CPU runtime
        from perception.active_learning.predict import predict_frames as predict_fn
    cfg = load_cfg(config)
    check_round(cfg, k)
    clip_once(cfg)
    local, runs = Path(local), Path(runs)
    out = round_dir(runs, k)
    if (out / "picks.csv").exists():
        print(f"Round {k} was already selected ({out / 'picks.csv'}): not picked again.")
        backup = local_archives(cfg, data_root, local)
        labels = ensure_labels(cfg, local, backup, "train")
        rows = read_picks(out)
    else:
        # Inputs first (earlier rounds, selector models): stop before the slow part.
        before = earlier_picks(runs, k)
        models = {s: selector(cfg, runs, k, s) for s in cfg["strategies"] if s in MODEL_STRATEGIES}
        backup = local_archives(cfg, data_root, local)  # Drive -> local disk; read only there
        labels = ensure_labels(cfg, local, backup, "train")
        rows = _pick_round(cfg, k, local, labels, backup, runs, before, models, predict_fn)
    cvat = out / "cvat"
    if not (cvat / "manifest.csv").exists():
        to_label = [f for frames in jobs(rows).values() for f in frames]
        extract(backup, labels, "train", to_label)
        export_round(cvat, k, rows, merged(cfg, labels, "train"), labels / "train", cfg["classes"])
    summary = json.loads((out / "run.json").read_text())
    print(f"Round {k}: to label {summary['to_label']}, reused {summary['reused']}")
    print(f"CVAT jobs in {cvat}")
    return summary


def _pick_round(
    cfg: dict[str, Any],
    k: int,
    local: Path,
    labels: Path,
    backup: Path,
    runs: Path,
    before: list[dict[str, Any]],
    models: dict[str, Path | None],
    predict_fn: Callable[..., dict[str, Any]],
) -> list[dict[str, Any]]:
    pool, info = freeze_pool(cfg, local, backup, runs, k)
    teacher = as_frames(merged(cfg, labels, "train"))
    if missing := [f for f in pool if f not in teacher]:
        raise ValueError(f"{len(missing)} pool frames have no SAM 3 labels, e.g. {missing[:3]}")
    out = round_dir(runs, k)
    preds: dict[str, dict[str, Any]] = {}
    files = {}
    if models:
        extract(backup, labels, "train", pool)
    for name, ckpt in models.items():
        key = "coco" if ckpt is None else name
        cache = out / "predictions" / f"{key}.json"
        files[name] = str(cache)
        if key in preds:
            continue
        if cache.exists():
            preds[key] = json.loads(cache.read_text())
        else:
            print(f"Predicting {len(pool)} pool frames with {ckpt or 'plain COCO RF-DETR'}")
            preds[key] = predict_fn(ckpt, labels / "train", pool, cfg, cache)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(preds[key]))

    seed, picks, once = cfg["seed"], {}, clip_once(cfg)
    used_clips: dict[str, set[str]] = {}
    for name in cfg["strategies"]:
        mine = {r["frame"] for r in before if r["strategy"] == name}
        # "experiment": a clip this strategy used in an earlier round is skipped (other
        # strategies may still pick it). "round": only its earlier frames are skipped.
        used_clips[name] = {clip_of(f) for f in mine} if once == "experiment" else set()
        free = [f for f in pool if f not in mine and clip_of(f) not in used_clips[name]]
        if name == "random":
            scores = random_scores(free, f"{seed}-round{k}-random")
        elif name == "least_confident":
            p = preds["coco" if models[name] is None else name]
            scores = least_confident(p, free, cfg["least_confident"]["min_score"])
        elif name == "disagreement":
            d = cfg["disagreement"]
            p = preds["coco" if models[name] is None else name]
            scores = disagreement(teacher, p, free, d["iou"], d["student_threshold"])
        else:
            raise ValueError(f"unknown strategy {name}")
        n, per_clip = cfg["frames_per_round"], cfg["max_per_clip"]
        try:
            picks[name] = pick(scores, n, per_clip, f"{seed}-round{k}-{name}")
        except ValueError as e:
            raise ValueError(
                f"{name}, round {k}: {e} (clip_once: {once}; "
                f"{len(used_clips[name])} clips already used by {name})"
            ) from e

    rows = combine(picks, cfg["strategies"], labeled={r["frame"] for r in before})
    inputs = {"sam3_config_sha256": info["sam3_config_sha256"], "predictions": files}
    inputs["clip_once"] = once
    inputs["clips_used_before"] = {s: len(c) for s, c in used_clips.items()}
    inputs["pool"] = {
        "frames": len(pool),
        "frames_txt_sha256": sha256_file(runs / "pool/frames.txt"),
    }
    inputs["pool"] |= {"trial_frames_excluded": info["trial_frames_excluded"]}
    inputs["selectors"] = {
        s: (None if s not in models else "coco" if models[s] is None else str(models[s]))
        for s in cfg["strategies"]
    }
    write_round(out, k, rows, cfg, inputs)
    run = json.loads((out / "run.json").read_text())
    run["reused"] = {
        s: [r["frame"] for r in rows if r["strategy"] == s and r["job"] == REUSED]
        for s in cfg["strategies"]
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return rows


# --- (e) import + train + score --------------------------------------------------------------


def import_corrections(cfg: dict[str, Any], k: int, runs: Path, rows: list[dict[str, Any]]) -> Path:
    """Round k's CVAT exports -> corrections.json; labeling minutes -> labeling_time.csv / .json."""
    out, cvat = round_dir(runs, k), round_dir(runs, k) / "cvat"
    need = {job: cvat / job / CORRECTED for job in jobs(rows)}
    if missing := [str(p) for p in need.values() if not p.exists()]:
        raise FileNotFoundError(
            "CVAT exports missing. For each job export 'COCO 1.0', take "
            f"annotations/instances_default.json from the zip and save it as: {missing}"
        )
    exports = {job: json.loads(p.read_text()) for job, p in need.items()}
    coco = import_round(exports, cvat / "manifest.csv", cfg["classes"])
    text = json.dumps(coco)
    path = out / "corrections.json"
    if path.exists() and path.read_text() != text:
        done = [p for p in out.glob("*/seed_*") if finished(p)]
        if done:
            raise ValueError(
                f"The CVAT exports of round {k} changed after {len(done)} runs were scored with "
                f"the old ones (e.g. {done[0]}). Delete those run folders to retrain, or restore "
                "the exports."
            )
    path.write_text(text)
    log = read_log(cvat / "timing_log.csv", rows)
    earlier = earlier_minutes(runs, k)
    write_frame_log(out / "labeling_time.csv", frame_minutes(log, rows, earlier, round_no=k))
    minutes = {"strategy_minutes": strategy_minutes(log, rows, earlier)}
    minutes["human_minutes"] = round(sum(r["minutes"] for r in log.values()), 4)
    minutes["reused_frames"] = {
        s: sorted(r["frame"] for r in rows if r["strategy"] == s and r["job"] == REUSED)
        for s in cfg["strategies"]
    }
    (out / "labeling_time.json").write_text(json.dumps(minutes, indent=2) + "\n")
    return path


def earlier_minutes(runs: Path, k: int) -> dict[str, dict[str, Any]]:
    """{frame: {round, minutes}} of every frame labeled in rounds 1..k-1 (their frame logs)."""
    out: dict[str, dict[str, Any]] = {}
    for j in range(1, k):
        path = round_dir(runs, j) / "labeling_time.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run section (e) for round {j} first")
        out |= read_frame_log(path)
    return out


def all_corrections(runs: Path, k: int, classes: list[str]) -> dict[str, Any]:
    """The corrected frames of rounds 1..k as one COCO file (each frame is labeled in one round)."""
    out: dict[str, Any] = {"images": [], "annotations": []}
    out["categories"] = [
        {"id": i + 1, "name": c, "supercategory": ""} for i, c in enumerate(classes)
    ]
    for j in range(1, k + 1):
        path = round_dir(runs, j) / "corrections.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run section (e) for round {j} first")
        coco = json.loads(path.read_text())
        if [c["name"] for c in coco["categories"]] != classes:
            raise ValueError(f"{path} does not have exactly the classes {classes}")
        new = {}
        for image in coco["images"]:
            new[image["id"]] = len(out["images"]) + 1
            out["images"].append(image | {"id": new[image["id"]]})
        for a in coco["annotations"]:
            out["annotations"].append(a | {"id": len(out["annotations"]) + 1})
            out["annotations"][-1]["image_id"] = new[a["image_id"]]
    return out


def points(cfg: dict[str, Any], all_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The training frames of each strategy (all its picks so far) and of the control."""
    frames = {
        s: sorted({r["frame"] for r in all_rows if r["strategy"] == s}) for s in cfg["strategies"]
    }
    return frames | {CONTROL: frames[cfg["control_frames"]]}


def run_config(
    cfg: dict[str, Any], recipe: dict[str, Any], name: str, dataset: str
) -> dict[str, Any]:
    """The one recipe, with the trial's freezing and epochs; always starts from plain COCO."""
    t = cfg["training"]
    if t.get("freeze_encoder") is None or t.get("epochs") is None:
        raise ValueError(
            "Set training.freeze_encoder and training.epochs in configs/active_learning/al_v1.yaml "
            "from the recipe trial (section c) before training any round"
        )
    run = copy.deepcopy(recipe) | {
        "name": name,
        "dataset": dataset,
        "model": cfg["student"]["model"],
    }
    if (run.get("model_options") or {}) or run.get("coco_start") != {}:
        raise ValueError(
            "the recipe must start from plain COCO: model_options {} and coco_start {}"
        )
    run["model_options"] = {"freeze_encoder": bool(t["freeze_encoder"])}
    epochs = int(t["epochs"])
    # SAM 3 valid is only for monitoring: scored every `eval_every` epochs (null: at the end only).
    # RF-DETR always scores the last epoch too. The recipe trial keeps every epoch.
    every = epochs if t.get("eval_every") is None else int(t["eval_every"])
    if not 1 <= every <= epochs or epochs % every:
        raise ValueError(
            f"training.eval_every must divide training.epochs ({epochs}); got {t['eval_every']}"
        )
    run["train"] = dict(run["train"]) | {"epochs": epochs, "eval_interval": every}
    return run


def train_round(
    config: str | Path,
    k: int,
    local: str | Path,
    data_root: str | Path,
    runs: str | Path,
    train_fn: Callable[..., Any] | None = None,
    compare_fn: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Import round k's corrections, then train + score every strategy, the control, every seed."""
    if train_fn is None:
        require_gpu()  # before anything is copied: nothing trains on a CPU runtime
        from perception.detector.train import train as train_fn
    cfg = load_cfg(config)
    check_round(cfg, k)
    local, runs = Path(local), Path(runs)
    out = round_dir(runs, k)
    if not (out / "picks.csv").exists():
        raise FileNotFoundError(f"round {k} was never selected: run section (d) for round {k}")
    recipe = yaml.safe_load((REPO / cfg["recipe"]).read_text())
    run_config(cfg, recipe, "check", "check")  # stop now if freezing / epochs are not set
    rows = read_picks(out)
    import_corrections(cfg, k, runs, rows)
    all_rows = earlier_picks(runs, k) + rows
    frames = points(cfg, all_rows)
    pool = json.loads((runs / "pool/pool.json").read_text())

    backup = local_archives(cfg, data_root, local)  # Drive -> local disk; read only there
    labels = ensure_labels(cfg, local, backup, "train")
    ensure_labels(cfg, local, backup, "valid")
    valid = merged(cfg, labels, "valid")
    valid_frames = valid_sample(valid, recipe["labels"]["valid_images"], cfg["seed"])
    extract(backup, labels, "train", sorted({f for fs in frames.values() for f in fs}))
    extract(backup, labels, "valid", valid_frames)
    corrected = all_corrections(runs, k, cfg["classes"])
    sam3 = merged(cfg, labels, "train")
    sha = config_sha256(backup)
    corrections_sha = {
        j: sha256_file(round_dir(runs, j) / "corrections.json") for j in range(1, k + 1)
    }

    seeds, keep = cfg["training"]["seeds"], set(cfg["training"]["keep_weights"])
    if seeds[0] not in keep:
        raise ValueError(f"training.keep_weights must include {seeds[0]}: its models select")
    built, results = set(), []
    for seed in seeds:  # seed 0 of everything first: the next round's selectors
        for name, used in frames.items():
            folder = run_dir(runs, k, name, seed)
            if finished(folder):
                print(f"round {k} {name} seed {seed}: already scored, skipped")
                results.append(json.loads((folder / "run.json").read_text()))
                continue
            dataset = f"al/{cfg['name']}/round_{k}/{name}"
            if name not in built:
                coco = sam3 if name == CONTROL else corrected
                if missing := sorted(set(used) - {i["file_name"] for i in coco["images"]}):
                    raise ValueError(f"{name}: no labels for {missing[:3]}")
                write_split(coco, used, labels / "train", local / dataset / "train")
                write_split(valid, valid_frames, labels / "valid", local / dataset / "valid")
                built.add(name)
            run_cfg = run_config(cfg, recipe, f"{cfg['name']}-r{k}-{name}", dataset)
            work = local / "al-train" / cfg["name"] / f"round_{k}" / name / f"seed_{seed}"
            work.mkdir(parents=True, exist_ok=True)
            (work / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
            print(f"=== round {k} {name} seed {seed}: training on {len(used)} frames ===")
            train_fn(work / "config.yaml", local, seed, work)
            final = work / cfg["checkpoint_file"]
            if not final.exists():
                raise FileNotFoundError(f"{final} is missing after training")
            folder.mkdir(parents=True, exist_ok=True)
            for extra_file in ("metrics.csv", "config.yaml"):
                if (work / extra_file).exists():
                    shutil.copyfile(work / extra_file, folder / extra_file)
            kept = None
            if seed in keep:
                kept = folder / cfg["checkpoint_file"]
                shutil.copyfile(final, kept)
            extra = {"strategy": name, "round": k, "seed": seed, "selection_seed": cfg["seed"]}
            extra |= {"frames": used, "labels": "sam3_raw" if name == CONTROL else "corrected"}
            extra |= {"start": "plain COCO", "train_config": run_cfg}
            extra["selector"] = name in MODEL_STRATEGIES and seed == seeds[0] and k < cfg["rounds"]
            extra |= {"weights": None if kept is None else str(kept), "sam3_config_sha256": sha}
            extra |= {"corrections_sha256": corrections_sha, "valid_frames": len(valid_frames)}
            extra["pool"] = {"frames": pool["frames"]}
            extra["pool"]["trial_frames_excluded"] = len(pool["trial_frames_excluded"])
            results.append(
                score_golden(
                    config, data_root, folder, final, len(used), compare_fn, extra, local=local
                )
            )
    return results


def summary_table(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per run: strategy, seed, frames, golden A mAP@[.5:.95] (clean, all classes)."""
    rows = []
    for r in results:
        clean = (r["scores"].get("fine_tuned") or {}).get("clean") or {}
        ap = (clean.get("all") or {}).get("AP")
        rows.append({"round": r["round"], "strategy": r["strategy"], "seed": r["seed"]})
        rows[-1] |= {"frames": r["frames_labeled"], "golden_A_AP": ap}
    return rows
