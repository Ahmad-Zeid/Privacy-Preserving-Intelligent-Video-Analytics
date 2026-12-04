"""Hyperparameter search for RF-DETR: many short trials, then more time for the best ones.

    python -m perception.detector.search --config configs/detector/search.yaml \
        --data-root /content/data --out-dir /content/drive/MyDrive/faceblind-va/runs/search

Every trial is a normal training run (perception/detector/train.py) in its own process, so a crash
or out-of-memory error doesn't stop the search. Run the same command again after a disconnect:
finished trials are skipped. `results.json` lists every trial, its settings and its score.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from perception.detector.train import run_score
from perception.gpus import gpu_env, gpu_ids, run_on_gpus

REPO = Path(__file__).resolve().parents[2]


def sample_trials(space: dict[str, list], n: int, seed: int) -> list[dict[str, Any]]:
    """n different settings. The first is {}: the base config unchanged."""
    rng, trials = random.Random(seed), [{}]
    while len(trials) < n:
        choice = {key: rng.choice(values) for key, values in space.items()}
        if choice not in trials:
            trials.append(choice)
    return trials


def trial_config(base: dict, choice: dict[str, Any], stage: dict, name: str) -> dict[str, Any]:
    """Base + this trial's choices ("train.lr" sets cfg["train"]["lr"]) + the stage's limits."""
    cfg = copy.deepcopy(base) | {"name": name}
    for key, value in choice.items():
        *parents, last = key.split(".")
        part = cfg
        for p in parents:
            part = part.setdefault(p, {})
        part[last] = value
    cfg["train"]["epochs"] = stage["epochs"]
    limits = {k: stage[k] for k in ("train_images", "valid_images") if k in stage}
    if limits:
        cfg["labels"] = cfg.get("labels", {}) | limits
    return cfg


def run_trial(
    cfg: dict, data_root: Path, out: Path, seed: int, keep_weights: bool, gpu: str = ""
) -> float | None:
    """Train one trial and return its score (None if it crashed). Short trials keep no weights."""
    done = out / "run.json"
    if done.exists() and (score := run_score(json.loads(done.read_text()))) is not None:
        return score
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        work = out if keep_weights else Path(tmp) / "run"
        cmd = [sys.executable, "-m", "perception.detector.train", "--config", str(config)]
        cmd += ["--data-root", str(data_root), "--out-dir", str(work), "--seed", str(seed)]
        with (out / "log.txt").open("w") as log:
            env = gpu_env(gpu)
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        if not keep_weights:
            for f in ("run.json", "metrics.csv"):
                if (work / f).exists():
                    shutil.copyfile(work / f, out / f)
    return run_score(json.loads(done.read_text())) if done.exists() else None


def search(
    config: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    run: Callable = run_trial,
    gpus: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run the whole search, one trial per GPU at a time (list a GPU twice for two at a time)."""
    cfg = yaml.safe_load(Path(config).read_text())
    base = yaml.safe_load((REPO / cfg["base"]).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials = list(enumerate(sample_trials(cfg["space"], cfg["stages"][0]["trials"], cfg["seed"])))
    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    for s, stage in enumerate(cfg["stages"], 1):
        before = len(results)

        def work(job, gpu, s=s, stage=stage, before=before):
            i, choice = job
            name = f"stage{s}-trial{i:02d}"
            trial = trial_config(base, choice, stage, name)
            full = "train_images" not in stage
            score = run(trial, Path(data_root), out / name, cfg["seed"], keep_weights=full, gpu=gpu)
            with lock:
                results.append({"trial": name, "score": score, "settings": choice})
                (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                shown = "failed, see log.txt" if score is None else f"mAP {score:.3f}"
                n = f"{len(results) - before}/{stage['trials']}"
                print(f"stage {s}: {n} {name}: {shown}  {choice}", flush=True)
            return score, i, choice

        done = run_on_gpus(trials[: stage["trials"]], work, gpus)
        ranked = sorted((r for r in done if r[0] is not None), key=lambda r: -r[0])
        trials = [(i, choice) for _, i, choice in ranked]
    return results


def repeat(
    run_dir: str | Path,
    data_root: str | Path,
    seeds: tuple[int, ...] = (1, 2),
    run=run_trial,
    gpus: list[str] | None = None,
) -> list[float]:
    """Train a finished run's settings again with other seeds: how much of a score is luck?"""
    first = json.loads((Path(run_dir) / "run.json").read_text())

    def work(seed, gpu):
        out = Path(f"{run_dir}-seed{seed}")
        return run(first["config"], Path(data_root), out, seed, keep_weights=False, gpu=gpu)

    scores = [run_score(first), *run_on_gpus(seeds, work, gpus)]
    done = [s for s in scores if s is not None]
    print(f"mAP of {len(done)} runs: {statistics.mean(done):.3f} +/- {statistics.pstdev(done):.3f}")
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--per-gpu", type=int, default=1, help="trials at the same time on each GPU")
    a = p.parse_args(argv)
    search(a.config, a.data_root, a.out_dir, gpus=gpu_ids() * a.per_gpu)


if __name__ == "__main__":
    main()
