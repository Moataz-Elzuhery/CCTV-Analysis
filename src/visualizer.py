"""Drawing helpers. Pure presentation: nothing here changes any analytics result."""

from __future__ import annotations

import cv2
import numpy as np

from src.schemas import Point, TrackedPerson

GREEN = (0, 200, 0)
BLUE = (255, 140, 0)
GRAY = (160, 160, 160)
CYAN = (255, 220, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 220)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZONE_FILL_ALPHA = 0.15


def draw_zones(
    frame: np.ndarray,
    zones: dict[str, tuple[Point, ...]],
    color: tuple[int, int, int] = CYAN,
) -> None:
    """Draw named polygon zones with a translucent fill."""
    if not zones:
        return
    overlay = frame.copy()
    for zone_name, polygon in zones.items():
        polygon_points = np.array([_to_int_point(vertex) for vertex in polygon], dtype=np.int32)
        cv2.fillPoly(overlay, [polygon_points], color)
        cv2.polylines(frame, [polygon_points], isClosed=True, color=color, thickness=2)
        label_x, label_y = _to_int_point(polygon[0])
        cv2.putText(frame, zone_name, (label_x + 6, max(label_y + 20, 18)), FONT, 0.55, color, 2)
    cv2.addWeighted(overlay, ZONE_FILL_ALPHA, frame, 1.0 - ZONE_FILL_ALPHA, 0, dst=frame)


def draw_people(
    frame: np.ndarray,
    people: list[TrackedPerson],
    in_zone_ids: set[int] | None = None,
    staff_ids: set[int] | None = None,
) -> None:
    """Draw bounding boxes with sequential display numbers (Staff 1..K, ID 1..N)."""
    staff_ids = staff_ids or set()
    visible_staff_ids = sorted(
        person.track_id for person in people if person.track_id in staff_ids
    )
    staff_display_number = {
        track_id: index + 1 for index, track_id in enumerate(visible_staff_ids)
    }

    visible_customer_ids = sorted(
        person.track_id
        for person in people
        if person.track_id not in staff_ids
        and (in_zone_ids is None or person.track_id in in_zone_ids)
    )
    customer_display_number = {
        track_id: index + 1 for index, track_id in enumerate(visible_customer_ids)
    }

    for person in people:
        is_staff = person.track_id in staff_ids
        is_inside_zone = not is_staff and (in_zone_ids is None or person.track_id in in_zone_ids)

        if is_staff:
            box_color, label = BLUE, f"Staff {staff_display_number[person.track_id]}"
        elif is_inside_zone:
            box_color, label = GREEN, f"ID {customer_display_number[person.track_id]}"
        else:
            box_color, label = GRAY, "Outside"

        left, top, right, bottom = person.box.as_int_tuple()
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
        cv2.putText(frame, label, (left, max(top - 8, 12)), FONT, 0.55, box_color, 2)
        if is_inside_zone:
            cv2.circle(frame, _to_int_point(person.box.bottom_center), 4, YELLOW, -1)


def draw_entry_line(
    frame: np.ndarray,
    line_start: Point,
    line_end: Point,
    color: tuple[int, int, int] = YELLOW,
) -> None:
    """Draw the virtual entrance counting line."""
    start_pixel = _to_int_point(line_start)
    end_pixel = _to_int_point(line_end)
    cv2.line(frame, start_pixel, end_pixel, color, 2)
    cv2.circle(frame, start_pixel, 5, color, -1)
    cv2.circle(frame, end_pixel, 5, color, -1)
    midpoint_x = (start_pixel[0] + end_pixel[0]) // 2
    midpoint_y = max((start_pixel[1] + end_pixel[1]) // 2 - 8, 16)
    cv2.putText(frame, "ENTRY", (midpoint_x, midpoint_y), FONT, 0.55, color, 2)


def draw_zone_counters(
    frame: np.ndarray,
    current_counts: dict[str, int],
    peak_counts: dict[str, int],
    staff_count: int | None = None,
    total_customers: int | None = None,
    entries: int | None = None,
    exits: int | None = None,
) -> None:
    """Draw the top-left summary panel showing live counts and peaks."""
    show_entry_line = entries is not None and exits is not None
    total_rows = (
        len(current_counts)
        + (1 if total_customers is not None else 0)
        + (1 if staff_count is not None else 0)
        + (1 if show_entry_line else 0)
    )
    panel_height = 16 + 30 * max(total_rows, 1)
    cv2.rectangle(frame, (0, 0), (310, panel_height), BLACK, -1)

    row_index = 0
    for zone_name, current_count in current_counts.items():
        peak_count = peak_counts.get(zone_name, current_count)
        counter_text = f"{zone_name}: {current_count} (peak {peak_count})"
        cv2.putText(frame, counter_text, (10, 30 + row_index * 30), FONT, 0.75, YELLOW, 2)
        row_index += 1

    if total_customers is not None:
        cv2.putText(frame, f"total: {total_customers}", (10, 30 + row_index * 30), FONT, 0.75, CYAN, 2)
        row_index += 1

    if staff_count is not None:
        cv2.putText(frame, f"staff: {staff_count}", (10, 30 + row_index * 30), FONT, 0.75, BLUE, 2)
        row_index += 1

    if show_entry_line:
        cv2.putText(
            frame, f"in: {entries} | out: {exits}", (10, 30 + row_index * 30), FONT, 0.75, GREEN, 2
        )


def draw_ppe_overlays(
    frame: np.ndarray,
    staff: list[TrackedPerson],
    ppe_statuses: dict[int, object],
) -> None:
    """Draw PPE sub-boxes (gloves/mask/hair_cover) and highlight non-compliant staff in red."""
    if not ppe_statuses:
        return
    item_colors = {
        "gloves": GREEN,
        "mask": CYAN,
        "hair_cover": YELLOW,
    }
    for person in staff:
        status = ppe_statuses.get(person.track_id)
        if status is None:
            continue
        for detection in status.detections:
            box_color = RED if detection.is_missing else item_colors.get(detection.item, GREEN)
            left, top, right, bottom = detection.box.as_int_tuple()
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            label = (
                f"{detection.item} missing"
                if detection.is_missing
                else f"{detection.item} {detection.confidence:.0%}"
            )
            cv2.putText(frame, label, (left, max(14, top - 5)), FONT, 0.45, box_color, 1, cv2.LINE_AA)

        if status.missing_items:
            left, top, right, bottom = person.box.as_int_tuple()
            cv2.rectangle(frame, (left, top), (right, bottom), RED, 2)
            missing_text = "Missing: " + ", ".join(status.missing_items)
            cv2.putText(frame, missing_text, (left, max(28, top + 18)), FONT, 0.5, RED, 2, cv2.LINE_AA)


def _to_int_point(point: Point) -> tuple[int, int]:
    return int(point[0]), int(point[1])
