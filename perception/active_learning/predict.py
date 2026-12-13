"""RF-DETR's boxes on every pool frame, for least_confident and disagreement (P2).

    from perception.active_learning.predict import predict_frames
    preds = predict_frames(checkpoint, images_dir, pool, cfg, cache=f"{RUNS}/round_2/p/x.json")

checkpoint None = plain COCO RF-DETR (round 1), else a fine-tuned last_ema.pth. Boxes come back in
the config's 4 classes (briefcase and shopping bag count as handbag, other classes are dropped),
every box down to the lowest score a strategy looks at. Every `save_every` frames the results so
far are saved next to `cache` (<name>.part.json): after a Colab disconnect, the next call starts
where it stopped.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


def threshold(cfg: dict[str, Any]) -> float:
    """The lowest score any strategy looks at: boxes below it are never needed."""
    bars = cfg["disagreement"]["student_threshold"].values()
    return min(cfg["least_confident"]["min_score"], *bars)


def to_dets(
    xyxy: Any, scores: Any, names: Any, classes: list[str], merge: dict[str, str]
) -> dict[str, list]:
    """One picture's boxes in the 4 classes: {boxes [x0, y0, x1, y1], scores, labels}."""
    out: dict[str, list] = {"boxes": [], "scores": [], "labels": []}
    for box, score, name in zip(xyxy, scores, names, strict=True):
        name = merge.get(str(name), str(name))
        if name in classes:
            out["boxes"].append([round(float(v), 1) for v in box])
            out["scores"].append(round(float(score), 4))
            out["labels"].append(name)
    return out


def load_model(size: str, checkpoint: str | Path | None) -> Any:
    import rfdetr

    from perception.detector.rfdetr_detector import SIZES

    cls = getattr(rfdetr, SIZES[size])
    return cls() if checkpoint is None else cls.from_checkpoint(str(checkpoint))


def _save(path: Path, data: dict[str, Any]) -> None:
    part = path.with_name(f"tmp_{path.name}")
    part.write_text(json.dumps(data))
    os.replace(part, path)


def predict_frames(
    checkpoint: str | Path | None,
    image_dir: str | Path,
    frames: list[str],
    cfg: dict[str, Any],
    cache: str | Path,
    model: Any = None,
    read: Callable[[Path], Any] | None = None,
    save_every: int = 500,
) -> dict[str, dict[str, list]]:
    """{frame: boxes} for every frame, in the config's 4 classes; resumes from <cache>.part.json."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    part = cache.with_name(f"{cache.stem}.part.json")
    done = json.loads(part.read_text()) if part.exists() else {}
    todo = [f for f in frames if f not in done]
    if todo and model is None:
        model = load_model(cfg["student"]["model"], checkpoint)
    if read is None:
        from PIL import Image

        def read(path: Path) -> Any:
            with Image.open(path) as im:
                return im.convert("RGB")

    batch, bar = cfg.get("predict_batch", 8), threshold(cfg)
    since_save = 0
    for i in range(0, len(todo), batch):
        names = todo[i : i + batch]
        dets = model.predict([read(Path(image_dir) / f) for f in names], threshold=bar)
        dets = dets if isinstance(dets, list) else [dets]
        for f, d in zip(names, dets, strict=True):
            done[f] = to_dets(
                d.xyxy, d.confidence, d.data["class_name"], cfg["classes"], cfg["merge"]
            )
        since_save += len(names)
        if since_save >= save_every:
            _save(part, done)
            since_save = 0
        if (i // batch) % 50 == 0:
            print(f"  {len(done)} of {len(frames)} frames", flush=True)
    part.unlink(missing_ok=True)
    return {f: done[f] for f in frames}
