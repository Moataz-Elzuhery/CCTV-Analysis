"""Plain data structures shared across the project (no logic, no I/O)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

Point = tuple[float, float]


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates (top-left origin).

    Uses standard YOLO/OpenCV naming:
      * (x1, y1) = top-left corner (left, top)
      * (x2, y2) = bottom-right corner (right, bottom)
    """

    x1: float  # left edge in pixels
    y1: float  # top edge in pixels
    x2: float  # right edge in pixels
    y2: float  # bottom edge in pixels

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
    timestamp: str = ""


@dataclass(frozen=True)
class ZoneCountEvent:
    """The number of people inside a zone changed."""

    frame_index: int
    zone: str
    count: int
    timestamp: str = ""


@dataclass(frozen=True)
class OccupancySample:
    """Per-second occupancy snapshot with wall-clock ISO timestamp and relative seconds."""

    timestamp: str
    time_s: float
    counts: dict[str, int]


@dataclass(frozen=True)
class DwellRecord:
    """Completed visit of a tracked customer inside a zone (e.g. `customers` or `queue`)."""

    zone: str
    track_id: int
    entered_at: str
    exited_at: str
    enter_time_s: float
    exit_time_s: float
    duration_s: float


@dataclass(frozen=True)
class OperationalIssue:
    """Actionable operational or service issue routed to a responsible department."""

    issue_type: str  # "cashier_absent" | "cashier_absent_with_queue" | "queue_congestion"
    department: str  # "operations" | "customer_service" | "food_safety"
    severity: str    # "warning" | "critical"
    started_at: str
    ended_at: str
    duration_s: float
    details: str
