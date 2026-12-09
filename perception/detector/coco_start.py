"""Start a fine-tune from the COCO class rows that match our classes, not from COCO's first rows.

COCO's pretrained class layer is indexed by COCO category id (row 0 unused, person = row 1). Our
fine-tunes are different: RF-DETR reads a Roboflow COCO folder with `remap_category_ids=True`, so
our categories, sorted by id, become labels 0..N-1, and label k is trained on row k (N + 1 rows,
the last one spare). When the dataset has fewer classes than COCO, RF-DETR keeps COCO's first rows
in order, so no class starts from its own COCO knowledge.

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
    """COCO row for each of our rows: index = RF-DETR's label (our category id - 1), value = COCO
    category id; the last row (spare, N + 1 rows in all) gets COCO's unused row 0.

    Bug fixed Dec 2026: rows used to be indexed by category id (row 0 empty), so every class
    started from the previous class's COCO row (person from an empty row, backpack from person).
    """
    if coco is None:
        from rfdetr.assets.coco_classes import COCO_CLASSES as coco

    coco_id = {name: i for i, name in coco.items()}
    ids = sorted(c["id"] for c in categories)
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError(f"category ids must be 1..{len(ids)}, got {ids}")
    rows = [0] * (len(ids) + 1)  # last row: spare, gets COCO's row 0 (no class)
    for c in categories:
        name = relatives.get(c["name"], c["name"])
        if name not in coco_id:
            raise ValueError(f"{c['name']!r} is not a COCO class: give it a relative in coco_start")
        rows[c["id"] - 1] = coco_id[name]  # label = position in id order = id - 1 (ids 1..N)
    return rows


def coco_start_weights(
    coco_weights: str | Path, categories: list[dict[str, Any]], relatives: dict, out: Path
) -> Path:
    """Write COCO weights whose class layers have our classes' rows, for `pretrain_weights`."""
    import torch

    if out.exists():
        return out
    rows = torch.tensor(coco_rows(categories, relatives))
    ckpt = torch.load(coco_weights, map_location="cpu", weights_only=False)
    for key, value in ckpt["model"].items():
        if "class_embed" in key:  # the final class layer and the encoder's proposal class layers
            ckpt["model"][key] = value[rows].clone()
    ckpt = {k: v for k, v in ckpt.items() if k not in ("optimizer", "lr_scheduler")}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    return out
