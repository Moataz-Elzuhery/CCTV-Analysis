"""Count people currently inside named polygon zones (live occupancy + peak)."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import Point, TrackedPerson, ZoneCountEvent


def point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    """Ray-casting test: True if `point` lies inside `polygon`."""
    px, py = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


@dataclass(frozen=True)
class ZoneUpdate:
    """Per-frame result returned by `ZoneCounter.update`."""

    people_by_zone: dict[str, list[TrackedPerson]]
    events: list[ZoneCountEvent]


class ZoneCounter:
    """Tracks live occupancy and peak count inside one or more polygon zones.

    Unlike line crossing or raw `len(unique_track_ids)`, live occupancy stays
    accurate even if the tracker occasionally reassigns an ID after occlusion.
    """

    def __init__(
        self,
        zones: dict[str, tuple[Point, ...]],
        *,
        track_unique_ids: bool = True,
    ) -> None:
        if not zones:
            raise ValueError("At least one zone is required")
        for name, polygon in zones.items():
            if len(polygon) < 3:
                raise ValueError(f"Zone {name!r} needs at least 3 points")

        self._zones = zones
        self._track_unique_ids = track_unique_ids
        self.current_counts: dict[str, int] = {name: 0 for name in zones}
        self.peak_counts: dict[str, int] = {name: 0 for name in zones}
        self.unique_track_ids: dict[str, set[int]] = {name: set() for name in zones}

    def update(self, people: list[TrackedPerson], frame_index: int) -> ZoneUpdate:
        """Feed one frame's confirmed tracked people; returns who is in each zone."""
        people_by_zone: dict[str, list[TrackedPerson]] = {}
        events: list[ZoneCountEvent] = []

        for name, polygon in self._zones.items():
            inside = [p for p in people if point_in_polygon(p.box.bottom_center, polygon)]
            people_by_zone[name] = inside
            if self._track_unique_ids:
                self.unique_track_ids[name].update(p.track_id for p in inside)

            count = len(inside)
            if count != self.current_counts[name]:
                self.current_counts[name] = count
                events.append(ZoneCountEvent(frame_index, name, count))
            if count > self.peak_counts[name]:
                self.peak_counts[name] = count

        return ZoneUpdate(people_by_zone=people_by_zone, events=events)
