"""Score an active-learning model on golden A, the 100 hand-labeled test frames (P2).

    python -m perception.active_learning.score_golden --config configs/active_learning/al_v1.yaml \
        --data-root /content/drive/MyDrive/faceblind-va/data --out-dir <runs>/al-v1/x0 \
        --local /content/data

Without a checkpoint (the config's `student.checkpoint: null`) this scores plain COCO RF-DETR: the
point x = 0 of the learning curve. Golden A's folder, split and class renames (briefcase and
shopping bag count as handbag) come from the `golden` config, scored by
evaluation/team1/detection_map.py compare() on clean and damaged pictures. Writes scores.json
(compare's own output) and run.json (commit, config, seed, checkpoint, frames labeled, scores).

Golden A is copied from Drive to the local disk first (`local_golden`: pictures already copied are
skipped, the answer key is copied again, Drive drops are retried) and compare() reads only that
copy: a training round scores 12 models, about 400 picture reads each.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from perception.active_learning.archive import config_sha256, copy_files, retry
from perception.detector.train import git_commit
from perception.labeling.golden_prelabels import check_out_dir
from perception.labeling.sam3_labels import REPO


def under(path: str | Path | None, root: str | Path) -> Path | None:
    """A config path: None stays None, an absolute path stays, a relative one is under root."""
    return None if path is None else Path(root) / path


ANNOTATIONS = "_annotations.coco.json"


def local_golden(
    golden: dict[str, Any],
    data_root: str | Path,
    local: str | Path,
    copy=shutil.copyfile,
    retries: int = 5,
    wait: float = 10,
    sleep=time.sleep,
) -> Path:
    """Copy golden A's split (answer key + every picture it lists) from data_root to local.

    Pictures already copied are skipped; the answer key is always copied again (tiny). Drive drops
    are retried, then DriveError. Returns the local dataset folder to pass to compare().
    """
    drive = Path(data_root) / golden["dataset"] / golden["split"]
    here = Path(local) / golden["dataset"] / golden["split"]
    opts = {"copy": copy, "retries": retries, "wait": wait, "sleep": sleep}

    def present() -> bool:  # Path.exists() would say False when Drive drops; this retries instead
        try:
            os.stat(drive / ANNOTATIONS)
        except FileNotFoundError:
            return False
        return True

    if not retry(present, f"looking for {drive / ANNOTATIONS}", retries, wait, sleep):
        raise FileNotFoundError(
            f"golden A is not at {drive / ANNOTATIONS}: is the faceblind-va shortcut in My Drive?"
        )
    copy_files(drive, here, [ANNOTATIONS], refresh=[ANNOTATIONS], **opts)
    names = [i["file_name"] for i in json.loads((here / ANNOTATIONS).read_text())["images"]]
    copy_files(drive, here, names, what="golden A pictures", **opts)
    return here.parent


def score_golden(
    config: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    checkpoint: str | Path | None = None,
    frames_labeled: int = 0,
    run_compare: Callable[..., dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
    *,
    local: str | Path,
) -> dict[str, Any]:
    """Score a checkpoint (default: the config's; None = plain COCO) on golden A; returns run.json.

    `frames_labeled`: how many corrected frames the model was trained on (the learning curve's x).
    `extra`: more fields for run.json (strategy, round, training seed...); they win over the rest.
    `local`: the local disk (e.g. /content/data); golden A is copied there and read only there.
    """
    if run_compare is None:
        from evaluation.team1.detection_map import compare as run_compare
    cfg = yaml.safe_load(Path(config).read_text())
    golden = yaml.safe_load((REPO / cfg["golden"]).read_text())
    ckpt = under(checkpoint if checkpoint is not None else cfg["student"]["checkpoint"], data_root)
    out = Path(out_dir)
    check_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = local_golden(golden, data_root, local)
    scores = run_compare(
        cfg["student"]["model"],
        dataset,
        out=out / "scores.json",
        checkpoint=ckpt,
        split=golden["split"],
        rename=golden["rename"],
    )
    run = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    run |= {"config": cfg, "golden": golden, "seed": cfg["seed"]}
    run["golden_source"] = str(Path(data_root) / golden["dataset"])  # copied to `dataset` first
    run |= {"checkpoint": None if ckpt is None else str(ckpt), "frames_labeled": frames_labeled}
    sam3_config = Path(data_root) / cfg["pseudo_labels"] / "config.json"
    run["sam3_config_sha256"] = config_sha256(sam3_config.parent) if sam3_config.exists() else None
    run |= extra or {}
    run["scores"] = scores
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--checkpoint", help="default: the config's student.checkpoint (null = COCO)")
    p.add_argument("--frames-labeled", type=int, default=0)
    p.add_argument("--local", type=Path, required=True, help="local disk: golden A is copied here")
    a = p.parse_args(argv)
    score_golden(a.config, a.data_root, a.out_dir, a.checkpoint, a.frames_labeled, local=a.local)


if __name__ == "__main__":
    main()
