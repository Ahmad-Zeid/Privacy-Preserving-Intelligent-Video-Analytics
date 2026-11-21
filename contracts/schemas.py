"""Data contracts between Team 1 (perception) and Team 2 (behavior).

    Team 1 writes  tracks.jsonl
    Team 2 reads   tracks.jsonl  -> writes ownership.jsonl, events.jsonl
    Team 1's API and dashboard read all three.

All files are JSON Lines. Boxes are [x1, y1, x2, y2] in pixels of the original video.
`t` is seconds from the start of the video. Track IDs are scoped to one video.

STATUS: draft v0.1. Changing this file needs a reviewer from EACH team (see contracts/README.md).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1"
NUM_KEYPOINTS = 17  # COCO-17 order


def _check_bbox(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must satisfy x1 < x2 and y1 < y2, got {b}")
    return b


BBox = Annotated[tuple[float, float, float, float], AfterValidator(_check_bbox)]
Score = Annotated[float, Field(ge=0.0, le=1.0)]
Seconds = Annotated[float, Field(ge=0.0)]
TrackId = Annotated[int, Field(ge=0)]


class _Strict(BaseModel):
    # Unknown fields are rejected so silent schema drift fails loudly.
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- tracks.jsonl (Team 1)


class Track(_Strict):
    track_id: TrackId
    cls: str = Field(min_length=1, description="e.g. person, backpack, handbag, suitcase")
    bbox: BBox
    score: Score
    kpts: list[tuple[float, float, float]] | None = Field(
        default=None, description="Persons only: 17 x [x, y, conf] in COCO order"
    )
    head_bbox: BBox | None = Field(default=None, description="Region that was blurred")
    floor_xy: tuple[float, float] | None = Field(
        default=None, description="Foot point on the floor in metres (homography/camera model)"
    )

    @model_validator(mode="after")
    def _person_only_fields(self) -> Track:
        if self.kpts is not None and len(self.kpts) != NUM_KEYPOINTS:
            raise ValueError(f"kpts must have {NUM_KEYPOINTS} entries, got {len(self.kpts)}")
        if self.cls != "person" and (self.kpts is not None or self.head_bbox is not None):
            raise ValueError("kpts and head_bbox are only allowed on person tracks")
        return self


class TracksFrame(_Strict):
    """One record per sampled frame."""

    video_id: str = Field(min_length=1)
    frame: int = Field(ge=0)
    t: Seconds
    tracks: list[Track]


# ---------------------------------------------------------------- ownership.jsonl (Team 2)

OwnershipState = Literal["carried", "attended", "unattended", "abandoned", "unknown"]


class ObjectOwnership(_Strict):
    object_track_id: TrackId
    owner_track_id: TrackId | None
    owner_score: Score
    state: OwnershipState


class OwnershipFrame(_Strict):
    """One record per sampled frame."""

    video_id: str = Field(min_length=1)
    t: Seconds
    objects: list[ObjectOwnership]


# ---------------------------------------------------------------- events.jsonl (Team 2)


class Evidence(BaseModel):
    """Why the event fired. Free-form on purpose; `rule` is required for traceability."""

    model_config = ConfigDict(extra="allow")
    rule: str = Field(min_length=1)
    values: dict[str, Any] = Field(default_factory=dict)
    model_scores: dict[str, float] = Field(default_factory=dict)


class Event(_Strict):
    """One record per event. `type` is an indicator key from configs/indicators.yaml."""

    event_id: str = Field(min_length=1)
    video_id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    t_start: Seconds
    t_end: Seconds
    persons: list[TrackId] = Field(default_factory=list)
    objects: list[TrackId] = Field(default_factory=list)
    zone: str | None = None
    confidence: Score
    evidence: Evidence

    @model_validator(mode="after")
    def _time_order(self) -> Event:
        if self.t_end < self.t_start:
            raise ValueError("t_end must be >= t_start")
        return self


RECORD_TYPES: dict[str, type[BaseModel]] = {
    "tracks": TracksFrame,
    "ownership": OwnershipFrame,
    "events": Event,
}
