"""Start a fine-tune from the COCO class rows that match our classes, not from COCO's first rows.

Published COCO weights use sparse category IDs (person is row 1). RF-DETR 1.12 Roboflow
custom-dataset loading remaps sorted category IDs to ZERO-based slots (person becomes row 0).
Copy COCO rows into those slots; the extra unused classifier row belongs at the END.

Here every class starts from the COCO row with the same name; a class COCO doesn't have starts from
its closest COCO relative (`coco_start` in the detector config, e.g. briefcase: suitcase). All other
weights are COCO's, unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def coco_rows(
    categories: list[dict[str, Any]], relatives: dict[str, str], coco: dict[int, str] | None = None
) -> list[int]:
    """COCO source row for each zero-based custom slot, plus one trailing unused row."""
    if coco is None:
        from rfdetr.assets.coco_classes import COCO_CLASSES as coco

    coco_id = {name: i for i, name in coco.items()}
    ids = sorted(c["id"] for c in categories)
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError(f"category ids must be 1..{len(ids)}, got {ids}")
    rows = [0] * (len(ids) + 1)  # extra unused output at the end, never before person
    for c in categories:
        name = relatives.get(c["name"], c["name"])
        if name not in coco_id:
            raise ValueError(f"{c['name']!r} is not a COCO class: give it a relative in coco_start")
        rows[c["id"] - 1] = coco_id[name]
    return rows


def coco_start_weights(
    coco_weights: str | Path, categories: list[dict[str, Any]], relatives: dict, out: Path
) -> Path:
    """Write COCO weights whose class layers have our classes' rows, for `pretrain_weights`."""
    import torch

    source_rows = coco_rows(categories, relatives)
    signature = {"version": 2, "source": str(coco_weights), "rows": source_rows}
    if out.exists():
        previous = torch.load(out, map_location="cpu", weights_only=False)
        if previous.get("faceblind_coco_start") == signature:
            return out
        del previous  # legacy files have the wrong leading unused row: rebuild them
    rows = torch.tensor(source_rows)
    ckpt = torch.load(coco_weights, map_location="cpu", weights_only=False)
    for key, value in ckpt["model"].items():
        if "class_embed" in key:  # the final class layer and the encoder's proposal class layers
            ckpt["model"][key] = value[rows].clone()
    ckpt = {k: v for k, v in ckpt.items() if k not in ("optimizer", "lr_scheduler")}
    ckpt["faceblind_coco_start"] = signature
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".part")
    torch.save(ckpt, partial)
    partial.replace(out)
    return out
