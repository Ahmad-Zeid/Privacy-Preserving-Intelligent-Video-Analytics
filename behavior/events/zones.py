"""Zones for one camera, from configs/zones/<camera_id>.yaml.

Polygons are in pixels of the camera's original resolution, the same frame as track boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str
    polygon: np.ndarray  # (N, 2) pixels
    image_size: tuple[int, int] | None = None  # (width, height) the polygon was drawn on


def load_zones(path: str | Path | None) -> dict[str, Zone]:
    """All zones of one camera file; an empty dict when no file is given."""
    if path is None:
        return {}
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    size = tuple(cfg["image_size"]) if cfg.get("image_size") else None
    return {
        name: Zone(name, z.get("kind", "generic"), np.asarray(z["polygon"], dtype=float), size)
        for name, z in (cfg.get("zones") or {}).items()
    }


def select_zones(spec: dict[str, Any], zones: dict[str, Zone]) -> list[Zone]:
    """Zones an indicator applies to: its listed `zones` names, else every zone whose kind is in
    `zone_kinds`, else every zone of the camera. Listed names missing from this camera are skipped
    (one indicators.yaml serves many cameras)."""
    names = spec.get("zones") or []
    if names:
        return [zones[n] for n in names if n in zones]
    kinds = spec.get("zone_kinds") or []
    if kinds:
        return [z for z in zones.values() if z.kind in kinds]
    return list(zones.values())
