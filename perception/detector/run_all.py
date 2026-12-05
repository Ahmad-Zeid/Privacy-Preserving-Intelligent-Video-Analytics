"""Everything, start to finish, on a rented GPU machine: label, train, search, score.

    python -m perception.detector.run_all --work /workspace/faceblind

Uses every GPU. Finished steps are skipped, so run the same command again if it stops. `--quick`
leaves out the search and the repeat runs. `--per-gpu 2` runs two trainings at once on each big GPU.
Needs HF_TOKEN with access to SAM 3, and: pip install -e ".[perception]" "rfdetr[train]"
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from evaluation.team1.detection_map import compare
from perception.detector.search import repeat, run_trial, search
from perception.detector.train import leaderboard
from perception.gpus import gpu_ids
from perception.labeling.sam3_labels import label_on_all_gpus

REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "configs/labeling/sam3_pseudo_v1.yaml"
STANDARD = REPO / "configs/detector/rfdetr_m_pseudolabel.yaml"
SEARCH = REPO / "configs/detector/search.yaml"


def run_all(work: str | Path, quick: bool = False, per_gpu: int = 1, max_clips: int | None = None):
    data, runs = Path(work) / "data", Path(work) / "runs"
    gpus = gpu_ids() * per_gpu
    print(f"GPU slots: {len(gpus)}", flush=True)
    dataset = label_on_all_gpus(LABELS, data, max_clips=max_clips)
    if not (runs / "original/scores.json").exists():
        compare("medium", dataset, runs / "original/scores.json")

    standard = yaml.safe_load(STANDARD.read_text())

    def train_standard():
        run_trial(standard, data, runs / "standard", 0, keep_weights=True, gpu=gpus[0])

    def train_search(slots):
        search(SEARCH, data, runs / "search", gpus=slots)

    if quick:
        train_standard()
    elif len(gpus) == 1:
        train_standard()
        train_search(gpus)
    else:  # the safe result on one slot, the search on the others
        with ThreadPoolExecutor(2) as pool:
            for job in [pool.submit(train_standard), pool.submit(train_search, gpus[1:])]:
                job.result()

    ranked = leaderboard(runs, "standard", "search/stage3-*")
    if not ranked:
        raise RuntimeError(f"no training finished: see {runs}/standard/log.txt")
    best = runs / ranked[0][1]
    size = json.loads((best / "run.json").read_text())["config"]["model"]
    weights = best / "checkpoint_best_total.pth"
    result = compare(size, dataset, best / "scores.json", checkpoint=weights, split="test")
    print(f"\nwinner: {best}")
    if not quick:
        repeat(best, data, gpus=gpus)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--work", type=Path, required=True, help="folder for pictures, labels and models"
    )
    p.add_argument("--quick", action="store_true", help="no search and no repeat runs")
    p.add_argument("--per-gpu", type=int, default=1, help="trainings at the same time on each GPU")
    p.add_argument(
        "--max-clips", type=int, help="label only this many videos per group: for a trial"
    )
    a = p.parse_args(argv)
    run_all(a.work, a.quick, a.per_gpu, a.max_clips)


if __name__ == "__main__":
    main()
