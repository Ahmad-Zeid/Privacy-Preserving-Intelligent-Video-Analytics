"""Safety checks before active-learning training (P2).

- require_gpu: nothing trains or predicts on a CPU runtime (Colab hands one out without a GPU).
- the starting model (epoch 0): RF-DETR built from coco_start, before any training, is scored on
  the same SAM 3-valid pictures the trial validates on, next to plain COCO RF-DETR. It holds COCO's
  own rows for our 4 classes, so it must score near COCO; far below means the class rows don't
  line up (the Dec 2026 coco_start off-by-one gave 0.012 against COCO's ~0.29).
- refuse_old_trial: a trial folder holding runs made before this check (e.g. the CPU run with the
  wrong coco_start) is never continued: train() would resume it and reuse its coco_start.pth.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

START_CHECK = "start_check.json"


class StartCheckError(ValueError):
    """The starting model scores far below plain COCO: do not train from it."""


def require_gpu(
    cuda_available: Callable[[], bool] | None = None,
    device_name: Callable[[], str] | None = None,
) -> str:
    """The GPU's name; stops with how to get one when there is none."""
    if cuda_available is None or device_name is None:
        import torch

        cuda_available = cuda_available or torch.cuda.is_available
        device_name = device_name or (lambda: torch.cuda.get_device_name(0))
    if not cuda_available():
        raise RuntimeError(
            "No GPU: this would train on the CPU. In Colab: Runtime -> Change runtime type -> "
            "T4 GPU, then run section (a) again."
        )
    return device_name()


def judge_start(start: float | None, coco: float | None, share: float) -> dict[str, Any]:
    """Passed if the starting model's AP >= share x plain COCO's; StartCheckError otherwise."""
    if not coco:
        raise StartCheckError(
            f"plain COCO RF-DETR scored {coco} on SAM 3 valid: the check cannot judge the start. "
            "Look at the valid labels (4 classes, boxes present)."
        )
    start = start or 0.0
    result = {"start_AP": start, "coco_AP": coco, "share": share}
    result |= {"ratio": round(start / coco, 4), "passed": start >= share * coco}
    if not result["passed"]:
        raise StartCheckError(
            f"The starting model (coco_start, before training) scores mAP {start:.3f} on SAM 3 "
            f"valid, plain COCO {coco:.3f}: below {share} x COCO. Its class rows don't match the "
            "classes (see perception/detector/coco_start.py). Training from it would waste the run."
        )
    return result


def named(model: Any, classes: list[str]) -> Any:
    """A model whose predictions are named by RF-DETR's label order (label k = classes[k]).

    The starting model has no class names of its own yet. Labels >= len(classes) (the spare last
    class row) are dropped.
    """

    class Named:
        def predict(self, image: Any, threshold: float) -> Any:
            det = model.predict(image, threshold=threshold)
            ids = np.asarray(det.class_id, int)
            keep = ids < len(classes)
            names = np.array([classes[i] for i in ids[keep]], dtype=object)
            return SimpleNamespace(
                xyxy=np.asarray(det.xyxy, float)[keep],
                confidence=np.asarray(det.confidence, float)[keep],
                class_id=ids[keep],
                data={"class_name": names},
            )

    return Named()


def score_start(
    dataset_dir: Path, recipe: dict[str, Any], classes: list[str], merge: dict, work: Path
) -> dict[str, float | None]:
    """mAP@[.5:.95] of the starting model and of plain COCO on the trial's valid view (GPU)."""
    import rfdetr
    import torch

    from evaluation.team1.detection_map import evaluate, summarize
    from perception.detector.coco_start import coco_start_weights
    from perception.detector.rfdetr_detector import SIZES
    from perception.detector.train import dataset_view

    size = getattr(rfdetr, SIZES[recipe["model"]])
    coco_model = size()
    categories = json.loads((dataset_dir / "train/_annotations.coco.json").read_text())
    start = coco_start_weights(
        coco_model.model_config.pretrain_weights,
        categories["categories"],
        recipe["coco_start"],
        work / "coco_start.pth",
    )
    start_model = named(size(pretrain_weights=str(start)), classes)
    out: dict[str, float | None] = {}
    with tempfile.TemporaryDirectory() as tmp:
        # the same pictures (and damaged share) as the trial's per-epoch validation
        view = dataset_view(dataset_dir, Path(tmp), recipe["labels"])
        for name, model in (("coco", coco_model), ("start", start_model)):
            ev = evaluate(model, view, "valid", damaged=False, rename=merge)
            names = [ev.cocoGt.cats[i]["name"] for i in ev.params.catIds]
            out[name] = summarize(ev.eval["precision"], names)["all"]["AP"]
    del coco_model, start_model
    torch.cuda.empty_cache()
    return out


def start_check(
    out: Path,
    dataset_dir: Path,
    recipe: dict[str, Any],
    cfg: dict[str, Any],
    scorer: Callable[..., dict[str, float | None]] | None = None,
) -> dict[str, Any]:
    """Epoch 0: score the start, compare with COCO, save out/start_check.json; stop if far below.

    A check that passed before is read back, not redone (the trial continues after a disconnect).
    """
    path = out / START_CHECK
    if path.exists() and json.loads(path.read_text()).get("passed"):
        return json.loads(path.read_text())
    scorer = scorer or score_start
    print("Epoch 0: scoring the starting model and plain COCO on SAM 3 valid (about 2 min)")
    scores = scorer(dataset_dir, recipe, cfg["classes"], cfg["merge"], out / "start_check")
    share = cfg["trial"]["start_check"]
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = judge_start(scores["start"], scores["coco"], share)
    except StartCheckError:
        failed = {"start_AP": scores["start"], "coco_AP": scores["coco"], "share": share}
        path.write_text(json.dumps(failed | {"passed": False}, indent=2) + "\n")
        raise
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Epoch 0: start mAP {result['start_AP']:.3f}, plain COCO {result['coco_AP']:.3f} (OK)")
    return result


def refuse_old_trial(out: Path, run_names: list[str]) -> None:
    """Stop if `out` holds trial runs but no passed start check: they were made by older code."""
    if not any((out / name).exists() for name in run_names):
        return
    path = out / START_CHECK
    if path.exists() and json.loads(path.read_text()).get("passed"):
        return
    raise ValueError(
        f"{out} holds trial runs made before the starting-model check (older code, possibly the "
        "wrong coco_start or a CPU run). Training would continue them. Delete the folder "
        f"{out} on Drive, then run this cell again."
    )
