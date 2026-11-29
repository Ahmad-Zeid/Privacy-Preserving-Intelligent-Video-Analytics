"""Shared pieces for the event rules: the scene, time intervals, geometry and Event builder.

Every rule has the signature `rule(scene, spec) -> list[Event]`, where `spec` is that indicator's
section of configs/indicators.yaml. Rules read thresholds only from `spec` / `scene.defaults` /
`scene.cfg`, never from constants in code.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from behavior.events.zones import Zone
from behavior.ownership.nearest_person import foot, inside_fraction, px_per_m
from contracts.schemas import Event, Evidence, OwnershipFrame, Track, TracksFrame

__all__ = ["foot", "inside_fraction", "px_per_m"]  # re-exported for the rules


@dataclass
class Scene:
    """Everything a rule may read for one video."""

    video_id: str
    frames: list[TracksFrame]
    ownership: list[OwnershipFrame]
    indicators: dict[
        str, Any
    ]  # `indicators` section of indicators.yaml (rules may read a base rule)
    defaults: dict[str, Any]  # `defaults` section of indicators.yaml
    cfg: dict[str, Any]  # behavior_skeleton.yaml (person height etc.)
    zones: dict[str, Zone] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.persons: list[dict[int, Track]] = []
        self.objects: list[dict[int, Track]] = []
        for fr in self.frames:
            self.persons.append({t.track_id: t for t in fr.tracks if t.cls == "person"})
            self.objects.append({t.track_id: t for t in fr.tracks if t.cls != "person"})
        self.times = [fr.t for fr in self.frames]
        self.index = {t: i for i, t in enumerate(self.times)}
        # Ownership frames are written one per tracks frame; index them by time.
        self.owner_at = {fr.t: {o.object_track_id: o for o in fr.objects} for fr in self.ownership}

    @property
    def max_gap_s(self) -> float:
        return float(self.defaults["max_gap_s"])

    def object_box(self, object_id: int, t: float):
        """The object's box at time t, or None if it isn't tracked in that frame."""
        i = self.index.get(t)
        tr = self.objects[i].get(object_id) if i is not None else None
        return tr.bbox if tr is not None else None


def runs(samples: Iterable[tuple[float, bool]], max_gap_s: float) -> list[tuple[float, float]]:
    """Turn time-sorted (t, condition) samples into [(t_start, t_end)] stretches where it held.

    A False sample ends a stretch. A *missing* stretch of samples (the track flickered out) ends it
    only if the gap is longer than `max_gap_s`.
    """
    out: list[tuple[float, float]] = []
    cur: list[float] | None = None
    for t, on in samples:
        if on:
            if cur is not None and t - cur[1] <= max_gap_s:
                cur[1] = t
            else:
                if cur is not None:
                    out.append((cur[0], cur[1]))
                cur = [t, t]
        elif cur is not None:
            out.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        out.append((cur[0], cur[1]))
    return out


def long_runs(
    samples: Iterable[tuple[float, bool]], min_s: float, max_gap_s: float
) -> list[tuple[float, float]]:
    """`runs` that last at least `min_s` seconds."""
    return [(a, b) for a, b in runs(samples, max_gap_s) if b - a >= min_s - 1e-9]


def point_in_polygon(pt: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray casting; points exactly on an edge may fall either way."""
    x, y = float(pt[0]), float(pt[1])
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def duration_confidence(duration_s: float, min_s: float) -> float:
    """Longer than the threshold = surer; reaches 1.0 at twice the threshold."""
    if min_s <= 0:
        return 1.0
    return round(min(1.0, max(0.0, duration_s / (2 * min_s))), 2)


def make_event(
    scene: Scene,
    type_: str,
    t_start: float,
    t_end: float,
    *,
    persons: list[int] | None = None,
    objects: list[int] | None = None,
    zone: str | None = None,
    confidence: float,
    rule: str,
    values: dict[str, Any] | None = None,
    model_scores: dict[str, float] | None = None,
) -> Event:
    persons, objects = persons or [], objects or []
    ids = "-".join(str(i) for i in [*persons, *objects]) or "none"
    t_start = round(max(0.0, t_start), 2)
    return Event(
        event_id=f"{scene.video_id}-{type_}-{ids}{'-' + zone if zone else ''}-{t_start:.1f}",
        video_id=scene.video_id,
        type=type_,
        t_start=t_start,
        t_end=round(max(t_start, t_end), 2),
        persons=persons,
        objects=objects,
        zone=zone,
        confidence=confidence,
        evidence=Evidence(rule=rule, values=values or {}, model_scores=model_scores or {}),
    )
