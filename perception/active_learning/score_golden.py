"""Score an active-learning model on golden A, the 100 hand-labeled test frames (P2).

    python -m perception.active_learning.score_golden --config configs/active_learning/al_v1.yaml \
        --data-root /content/drive/MyDrive/faceblind-va/data --out-dir <runs>/al-v1/x0

Without a checkpoint (the config's `student.checkpoint: null`) this scores plain COCO RF-DETR: the
point x = 0 of the learning curve. Golden A's folder, split and class renames (briefcase and
shopping bag count as handbag) come from the `golden` config, scored by
evaluation/team1/detection_map.py compare() on clean and damaged pictures. Writes scores.json
(compare's own output) and run.json (commit, config, seed, checkpoint, frames labeled, scores).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from perception.active_learning.archive import config_sha256
from perception.detector.train import git_commit
from perception.labeling.golden_prelabels import check_out_dir
from perception.labeling.sam3_labels import REPO


def under(path: str | Path | None, root: str | Path) -> Path | None:
    """A config path: None stays None, an absolute path stays, a relative one is under root."""
    return None if path is None else Path(root) / path


def score_golden(
    config: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    checkpoint: str | Path | None = None,
    frames_labeled: int = 0,
    run_compare: Callable[..., dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a checkpoint (default: the config's; None = plain COCO) on golden A; returns run.json.

    `frames_labeled`: how many corrected frames the model was trained on (the learning curve's x).
    `extra`: more fields for run.json (strategy, round, training seed...); they win over the rest.
    """
    if run_compare is None:
        from evaluation.team1.detection_map import compare as run_compare
    cfg = yaml.safe_load(Path(config).read_text())
    golden = yaml.safe_load((REPO / cfg["golden"]).read_text())
    ckpt = under(checkpoint if checkpoint is not None else cfg["student"]["checkpoint"], data_root)
    out = Path(out_dir)
    check_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    scores = run_compare(
        cfg["student"]["model"],
        Path(data_root) / golden["dataset"],
        out=out / "scores.json",
        checkpoint=ckpt,
        split=golden["split"],
        rename=golden["rename"],
    )
    run = {"git_commit": git_commit(), "created": datetime.now(UTC).isoformat(timespec="seconds")}
    run |= {"config": cfg, "golden": golden, "seed": cfg["seed"]}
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
    a = p.parse_args(argv)
    score_golden(a.config, a.data_root, a.out_dir, a.checkpoint, a.frames_labeled)


if __name__ == "__main__":
    main()
