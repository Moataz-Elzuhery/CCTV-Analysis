"""Drawing helpers. Pure presentation: nothing here changes any result."""

from __future__ import annotations

import cv2
import numpy as np

from src.schemas import Point, TrackedPerson

GREEN = (0, 200, 0)
BLUE = (255, 140, 0)
GRAY = (160, 160, 160)
CYAN = (255, 220, 0)
YELLOW = (0, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZONE_FILL_ALPHA = 0.15


def draw_zones(
    frame: np.ndarray,
    zones: dict[str, tuple[Point, ...]],
    color: tuple[int, int, int] = CYAN,
) -> None:
    if not zones:
        return
    overlay = frame.copy()
    for name, polygon in zones.items():
        pts = np.array([_to_int(p) for p in polygon], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        label_x, label_y = _to_int(polygon[0])
        cv2.putText(frame, name, (label_x + 6, max(label_y + 20, 18)), FONT, 0.55, color, 2)
    cv2.addWeighted(overlay, ZONE_FILL_ALPHA, frame, 1.0 - ZONE_FILL_ALPHA, 0, dst=frame)


def draw_people(
    frame: np.ndarray,
    people: list[TrackedPerson],
    in_zone_ids: set[int] | None = None,
    staff_ids: set[int] | None = None,
) -> None:
    staff_ids = staff_ids or set()
    for person in people:
        is_staff = person.track_id in staff_ids
        inside = not is_staff and (in_zone_ids is None or person.track_id in in_zone_ids)

        if is_staff:
            color, label = BLUE, f"Staff {person.track_id}"
        elif inside:
            color, label = GREEN, f"ID {person.track_id}"
        else:
            color, label = GRAY, f"ID {person.track_id}"

        x1, y1, x2, y2 = person.box.as_int_tuple()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 8, 12)), FONT, 0.55, color, 2)
        if inside:
            cv2.circle(frame, _to_int(person.box.bottom_center), 4, YELLOW, -1)


def draw_zone_counters(
    frame: np.ndarray,
    current_counts: dict[str, int],
    peak_counts: dict[str, int],
    staff_count: int | None = None,
) -> None:
    rows = len(current_counts) + (1 if staff_count is not None else 0)
    box_height = 16 + 30 * max(rows, 1)
    cv2.rectangle(frame, (0, 0), (310, box_height), BLACK, -1)

    row = 0
    for name, current in current_counts.items():
        peak = peak_counts.get(name, current)
        text = f"{name}: {current} (peak {peak})"
        cv2.putText(frame, text, (10, 30 + row * 30), FONT, 0.75, YELLOW, 2)
        row += 1

    if staff_count is not None:
        cv2.putText(frame, f"staff: {staff_count}", (10, 30 + row * 30), FONT, 0.75, BLUE, 2)


def _to_int(point: Point) -> tuple[int, int]:
    return int(point[0]), int(point[1])
