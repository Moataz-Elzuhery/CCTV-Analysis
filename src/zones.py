"""Count people currently inside named polygon zones (live occupancy + peak)."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import Point, TrackedPerson, ZoneCountEvent


def point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    """Ray-casting test: True if `point` lies inside `polygon`."""
    point_x, point_y = point
    is_inside = False
    previous_index = len(polygon) - 1
    for current_index, (current_x, current_y) in enumerate(polygon):
        previous_x, previous_y = polygon[previous_index]
        edge_crosses_ray = (current_y > point_y) != (previous_y > point_y)
        if edge_crosses_ray:
            intersection_x = (previous_x - current_x) * (point_y - current_y) / (
                previous_y - current_y
            ) + current_x
            if point_x < intersection_x:
                is_inside = not is_inside
        previous_index = current_index
    return is_inside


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

        for zone_name, polygon in self._zones.items():
            people_inside = [
                person for person in people if point_in_polygon(person.box.bottom_center, polygon)
            ]
            people_by_zone[zone_name] = people_inside
            if self._track_unique_ids:
                self.unique_track_ids[zone_name].update(person.track_id for person in people_inside)

            zone_count = len(people_inside)
            if zone_count != self.current_counts[zone_name]:
                self.current_counts[zone_name] = zone_count
                events.append(ZoneCountEvent(frame_index, zone_name, zone_count))
            if zone_count > self.peak_counts[zone_name]:
                self.peak_counts[zone_name] = zone_count

        return ZoneUpdate(people_by_zone=people_by_zone, events=events)
