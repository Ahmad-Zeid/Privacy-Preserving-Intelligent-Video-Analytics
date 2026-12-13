"""Resumable LR search: equal screens, full-data finalists, held-out scoring."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from perception.detector.final_run import audit, sanity, score, write_json
from perception.detector.train import git_commit
from perception.labeling.sam3_labels import REPO, label


def candidate_config(base: dict, choice: dict, search: dict, stage: str) -> dict:
    """Screens start from COCO; a promoted baseline keeps its original config."""
    cfg = copy.deepcopy(base)
    cfg["train"].update(lr=choice["lr"], lr_encoder=choice["lr_encoder"])
    if stage == "screen":
        cfg["name"] = f"pipeline-lr-screen-{choice['id']}"
        cfg["labels"]["train_images"] = search["screen"]["train_images"]
        cfg["train"].update(epochs=search["screen"]["epochs"], early_stopping=False)
    elif stage == "final":
        if choice["id"] == "baseline":
            if cfg != base:
                raise ValueError("baseline rates differ from the existing run; cannot resume it")
            return cfg
        cfg["name"] = f"pipeline-lr-final-{choice['id']}"
    else:
        raise ValueError(f"unknown stage {stage}")
    cfg["train"]["run"] = f"{cfg['name']}-s{search['seed']}"
    return cfg


def completed_score(out: Path) -> float:
    """Read the selected-model AP50:95 and require its checkpoint."""
    run = json.loads((out / "run.json").read_text())
    value = float(run["best_val"]["val/mAP_50_95"])
    if not math.isfinite(value) or not (out / "checkpoint_best_total.pth").is_file():
        raise ValueError(f"{out}: no valid completed score and checkpoint")
    return value


def class_scores(out: Path) -> dict:
    """Per-class scores at the best logged selected-model validation row."""
    rows = []
    for path in [out / "metrics.csv", *out.glob("metrics.before-resume-*.csv")]:
        with path.open() as stream:
            rows.extend(r for r in csv.DictReader(stream) if r.get("val/mAP_50_95"))
    best = max(rows, key=lambda row: float(row["val/mAP_50_95"]))
    return {k: float(v) for k, v in best.items() if v and k.startswith(("val/AP/", "val/ema_AP/"))}


def rank(rows: list[dict], count: int) -> list[dict]:
    if any(not math.isfinite(row["score"]) for row in rows):
        raise ValueError("nonfinite validation score")
    return sorted(rows, key=lambda row: (-row["score"], row["id"]))[:count]


def restore_labels(base: dict, data: Path, drive: Path) -> Path:
    """Restore completed archives only. Refuse to trigger SAM 3 or a fresh video download."""
    config = base["final_run"]["labeling_config"]
    labeling = yaml.safe_load((REPO / config).read_text())
    dataset = data / base["dataset"]
    for split in ("train", "valid"):
        for clip in (REPO / labeling["clips"][split]).read_text().split():
            local = dataset / "clips" / f"{clip}.json"
            saved = drive / "data" / base["dataset"] / f"{clip}.tar"
            if not local.is_file() and not saved.is_file():
                raise FileNotFoundError(
                    f"missing completed labels for {clip}; no automatic relabeling"
                )
    return label(config=config, data_root=data, backup=drive / "data", splits=("train", "valid"))


def mark_interrupted(out: Path) -> None:
    """Lightning may catch SIGINT and return normally: do not mistake that for a finished run."""
    path = out / "run.json"
    if path.exists():
        run = json.loads(path.read_text())
        if "best_val" in run:
            run["interrupted_best_val"] = run.pop("best_val")
        run["interrupted_for_search"] = True
        write_json(path, run)


def stop_baseline(original_repo: str, out: Path) -> None:
    """Stop the original training child, including one orphaned after Interrupt."""
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("The search handoff must run on the Linux Colab runtime")
    found = []
    for directory in proc.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / "cmdline").read_bytes().decode().split("\0")
            cwd = os.readlink(directory / "cwd")
        except (OSError, UnicodeError):
            continue
        if cwd == original_repo and "perception.detector.final_run" in args:
            index = args.index("perception.detector.final_run")
            if args[index + 1 : index + 2] == ["train"]:
                found.append(int(directory.name))
    if found and (out / "last.ckpt").exists():
        print(
            "Preserving the baseline resume checkpoint before stopping its process...", flush=True
        )
        shutil.copy2(out / "last.ckpt", out / "last-before-search.ckpt")
    for pid in found:
        print(f"Stopping original training process {pid}; keeping saved epochs.", flush=True)
        try:
            os.kill(pid, signal.SIGINT)
            for _ in range(15):
                if not Path(f"/proc/{pid}").exists():
                    break
                time.sleep(1)
            else:
                os.kill(pid, signal.SIGTERM)
                for _ in range(5):
                    if not Path(f"/proc/{pid}").exists():
                        break
                    time.sleep(1)
                else:
                    os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if found:
        mark_interrupted(out)
    print("Original training handoff finished. Saved checkpoints remain in", out, flush=True)


def run_candidate(cfg: dict, data: Path, out: Path, seed: int) -> float:
    """One GPU job at a time, with live output, persistent logs and recoverable checkpoints."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "search-config.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise ValueError(f"{out}: existing search configuration differs")
    path.write_text(yaml.safe_dump(cfg))
    run_file = out / "run.json"
    if run_file.exists():
        old = json.loads(run_file.read_text())
        if old["config"] != cfg or old["seed"] != seed:
            raise ValueError(f"{out}: existing run configuration/seed differs")
        if "best_val" in old:
            return completed_score(out)
    if (out / "last.ckpt").exists() and (out / "metrics.csv").exists():
        shutil.copy2(out / "metrics.csv", out / f"metrics.before-resume-{time.time_ns()}.csv")
    env = os.environ.copy()
    env["WANDB_DIR"] = str(out)
    env["WANDB_RUN_ID"] = hashlib.sha256(f"{out}:{seed}".encode()).hexdigest()[:16]
    command = [
        sys.executable,
        "-u",
        "-m",
        "perception.detector.train",
        "--config",
        str(path),
        "--data-root",
        str(data),
        "--out-dir",
        str(out),
        "--seed",
        str(seed),
    ]
    with (out / "search.log").open("a") as log:
        with subprocess.Popen(
            command,
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        ) as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                mark_interrupted(out)
                raise
    if code:
        raise RuntimeError(f"trial failed with exit {code}; inspect {out / 'search.log'}")
    value = completed_score(out)
    import wandb

    record = json.loads((out / "run.json").read_text())
    with wandb.init(
        project=cfg["train"]["project"],
        name=cfg["train"]["run"],
        id=env["WANDB_RUN_ID"],
        resume="allow",
        dir=str(out),
        config=record,
    ) as tracking:
        artifact = wandb.Artifact(cfg["name"], type="model", metadata={"git_commit": git_commit()})
        artifact.add_file(str(out / "checkpoint_best_total.pth"))
        artifact.add_file(str(out / "run.json"))
        tracking.log_artifact(artifact)
    return value


def search(config: Path, data: Path, drive: Path, *, runner=run_candidate) -> dict:
    settings = yaml.safe_load(config.read_text())
    base = yaml.safe_load((REPO / settings["base"]).read_text())
    root = drive / "runs/pipeline-lr-search-v1"
    dataset = data / base["dataset"]
    report = audit(dataset, base, check_images=False)
    manifest = {"search": settings, "base": base, "splits": report["splits"]}
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("search settings or data changed; refusing to mix incomparable trials")
    write_json(path, manifest)
    results = {"git_commit": git_commit(), "screen": [], "final": []}
    for stage, choices in (("screen", settings["candidates"]), ("final", None)):
        if stage == "final":
            promoted = {row["id"] for row in rank(results["screen"], settings["promote"])}
            choices = [c for c in settings["candidates"] if c["id"] in promoted]
        for choice in choices:
            cfg = candidate_config(base, choice, settings, stage)
            out = root / stage / choice["id"]
            if stage == "final" and choice["id"] == "baseline":
                out = drive / "runs" / f"{base['name']}-s{settings['seed']}"
                before = out / "run.json"
                if before.exists() and not (root / "baseline-before-search.json").exists():
                    write_json(root / "baseline-before-search.json", json.loads(before.read_text()))
            print(
                f"\n=== {stage}: {choice['id']} | lr={choice['lr']}, "
                f"encoder={choice['lr_encoder']} ===",
                flush=True,
            )
            value = runner(cfg, data, out, settings["seed"])
            results[stage].append(
                {
                    "id": choice["id"],
                    "score": value,
                    "out": str(out),
                    "config": cfg,
                    "per_class": class_scores(out),
                }
            )
            write_json(root / "results.json", results)
            print(f"Completed {stage} {choice['id']}: validation AP50:95={value:.4f}", flush=True)
    winner = rank(results["final"], 1)[0]
    write_json(root / "winner.json", winner)
    print("Search complete. Validation-selected winner:", winner["id"], flush=True)
    print(
        "Run the final scoring cell once. No test labels were used to select this model.",
        flush=True,
    )
    return winner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "score", "stop"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/detector/pipeline_lr_search.yaml")
    )
    parser.add_argument("--original-repo")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    base = yaml.safe_load((REPO / settings["base"]).read_text())
    root = args.drive / "runs/pipeline-lr-search-v1"
    if args.phase != "stop":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Use the existing Colab GPU runtime for this search")
        if importlib.metadata.version("rfdetr") != base["final_run"]["rfdetr_version"]:
            raise RuntimeError("The RF-DETR version differs from the declared search environment")
    if args.phase == "stop":
        if not args.original_repo:
            raise ValueError("--original-repo is required")
        baseline = args.drive / "runs" / f"{base['name']}-s{settings['seed']}"
        stop_baseline(args.original_repo, baseline)
    elif args.phase == "search":
        dataset = restore_labels(base, args.data_root, args.drive)
        audit(dataset, base)
        sanity(dataset, base, root)
        search(args.config, args.data_root, args.drive)
    else:
        winner = json.loads((root / "winner.json").read_text())
        score(winner["config"], args.data_root, args.drive, Path(winner["out"]))


if __name__ == "__main__":
    main()
