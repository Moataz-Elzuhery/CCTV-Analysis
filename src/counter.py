"""Count people entering/leaving by detecting crossings of a virtual line."""

from __future__ import annotations

import math

from src.config import STALE_TRACK_FRAMES
from src.schemas import CountEvent, Direction, Point, TrackedPerson


class LineCounter:
    """Counts a person each time their feet move from one side of the line to the other.

    Direction convention (image coordinates, y grows downward): walking from the
    left side of the line (start -> end) to its right side is an ENTRY. For the
    default left-to-right horizontal line this means "moving down the frame" is
    an entry. To flip it, swap `line_start` and `line_end`.

    Why this avoids double counting:
      * Only a change of side counts, so standing still never counts.
      * A dead-band (`margin_px`) around the line ignores people jittering on it.
      * State is kept per track ID, so one person is counted once per crossing.
    """

    def __init__(self, line_start: Point, line_end: Point, margin_px: float = 8.0) -> None:
        if line_start == line_end:
            raise ValueError("Counting line needs two different points")
        self._start = line_start
        self._end = line_end
        self._margin_px = margin_px
        self._length = math.dist(line_start, line_end)

        self._last_side: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self.entries = 0
        self.exits = 0

    def update(self, people: list[TrackedPerson], frame_index: int) -> list[CountEvent]:
        """Feed one frame's tracked people; returns the crossings that just happened."""
        events: list[CountEvent] = []

        for person in people:
            self._last_seen[person.track_id] = frame_index
            side = self._side_of(person.box.bottom_center)
            if side == 0:  # inside the dead-band: keep the previous side
                continue

            previous_side = self._last_side.get(person.track_id)
            self._last_side[person.track_id] = side
            if previous_side is None or previous_side == side:
                continue

            direction = Direction.ENTRY if side > 0 else Direction.EXIT
            self._register(direction)
            events.append(CountEvent(frame_index, person.track_id, direction))

        self._forget_stale(frame_index)
        return events

    def _side_of(self, point: Point) -> int:
        """+1 / -1 for the two sides of the line, 0 if within the dead-band."""
        (start_x, start_y), (end_x, end_y) = self._start, self._end
        point_x, point_y = point
        cross_product = (end_x - start_x) * (point_y - start_y) - (end_y - start_y) * (
            point_x - start_x
        )
        signed_distance = cross_product / self._length  # signed distance in pixels
        if abs(signed_distance) <= self._margin_px:
            return 0
        return 1 if signed_distance > 0 else -1

    def _register(self, direction: Direction) -> None:
        if direction is Direction.ENTRY:
            self.entries += 1
        else:
            self.exits += 1

    def _forget_stale(self, frame_index: int) -> None:
        cutoff = frame_index - STALE_TRACK_FRAMES
        stale_track_ids = [
            track_id for track_id, last_seen_frame in self._last_seen.items()
            if last_seen_frame < cutoff
        ]
        for track_id in stale_track_ids:
            del self._last_seen[track_id]
            self._last_side.pop(track_id, None)
