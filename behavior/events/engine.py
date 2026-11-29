"""Config-driven event engine: tracks + ownership + zones + configs/indicators.yaml -> events.

Each enabled indicator in indicators.yaml runs its rule from RULES. Thresholds come only from the
YAML, so Airbus can retune or switch indicators off without code changes. A new indicator type is a
new YAML entry plus a rule registered here.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from behavior.events.common import Scene
from behavior.events.ownership_rules import abandoned_object, object_left_in_zone, unattended_object
from behavior.events.transfer_rules import handoff, taken_by_non_owner
from behavior.events.zone_rules import loitering, restricted_zone_entry
from behavior.events.zones import Zone
from contracts.schemas import Event, OwnershipFrame, TracksFrame

Rule = Callable[[Scene, dict[str, Any]], list[Event]]
ActionScores = dict[int, list[tuple[float, dict[str, float]]]]  # as behavior.actions.predict

RULES: dict[str, Rule] = {
    "unattended_object": unattended_object,
    "abandoned_object": abandoned_object,
    "object_left_in_zone": object_left_in_zone,
    "handoff": handoff,
    "taken_by_non_owner": taken_by_non_owner,
    "restricted_zone_entry": restricted_zone_entry,
    "loitering": loitering,
}


def run_events(
    frames: list[TracksFrame],
    ownership: list[OwnershipFrame],
    indicators_cfg: dict[str, Any],
    cfg: dict[str, Any],
    zones: dict[str, Zone] | None = None,
    actions: ActionScores | None = None,
) -> list[Event]:
    """All events of one video, sorted by start time.

    `indicators_cfg` is the whole parsed indicators.yaml (`defaults` + `indicators`), `cfg` is
    behavior_skeleton.yaml, `zones` comes from `behavior.events.zones.load_zones` (no zones = the
    zone indicators produce nothing). `actions` is optional per-person action scores
    ({person: [(t, {class: prob})]}, from behavior.actions.predict.score_tracks); with them, each
    event gets its indicator's `supporting_actions` probabilities as evidence.
    """
    if not frames:
        return []
    indicators = indicators_cfg["indicators"]
    scene = Scene(
        video_id=frames[0].video_id,
        frames=frames,
        ownership=ownership,
        indicators=indicators,
        defaults=indicators_cfg["defaults"],
        cfg=cfg,
        zones=zones or {},
    )
    events: list[Event] = []
    for name, spec in indicators.items():
        if not spec.get("enabled", False):
            continue
        rule = RULES.get(name)
        if rule is None:
            warnings.warn(f"indicator {name!r} is enabled but has no rule; skipped", stacklevel=2)
            continue
        new = rule(scene, spec)
        if actions and spec.get("supporting_actions"):
            window = float(scene.defaults.get("action_window_s", 0.0))
            for ev in new:
                attach_action_scores(ev, spec["supporting_actions"], actions, window)
        events.extend(new)
    return sorted(events, key=lambda e: (e.t_start, e.type, e.event_id))


def attach_action_scores(
    ev: Event, classes: list[str], actions: ActionScores, window_s: float
) -> None:
    """Write the highest probability of each supporting action class among the event's persons,
    from `window_s` before the event starts to its end, as evidence.model_scores["action:<cls>"]."""
    for cls in classes:
        best = None
        for pid in ev.persons:
            for t, probs in actions.get(pid, []):
                if ev.t_start - window_s <= t <= ev.t_end and cls in probs:
                    best = probs[cls] if best is None else max(best, probs[cls])
        if best is not None:
            ev.evidence.model_scores[f"action:{cls}"] = round(float(best), 4)
