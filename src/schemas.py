"""Plain data structures shared across the project (no logic, no I/O)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

Point = tuple[float, float]


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates (top-left origin)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def bottom_center(self) -> Point:
        """Where the person's feet are. More stable than the box center for
        deciding which side of a floor line someone is standing on."""
        return (self.x1 + self.x2) / 2, self.y2

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)


@dataclass(frozen=True)
class Detection:
    """A person found in a single frame."""

    box: BoundingBox
    confidence: float


@dataclass(frozen=True)
class TrackedPerson:
    """A person followed across frames by the tracker."""

    track_id: int
    box: BoundingBox
    confidence: float
    role: str = "person"  # "person" (COCO) | "customer" | "staff" (custom model)


class Direction(str, Enum):
    ENTRY = "entry"
    EXIT = "exit"


@dataclass(frozen=True)
class CountEvent:
    """A person crossed the counting line."""

    frame_index: int
    track_id: int
    direction: Direction


@dataclass(frozen=True)
class ZoneCountEvent:
    """The number of people inside a zone changed."""

    frame_index: int
    zone: str
    count: int
