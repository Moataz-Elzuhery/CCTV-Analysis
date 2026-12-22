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
AMBER = (0, 165, 255)
RED = (0, 0, 220)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZONE_FILL_ALPHA = 0.15
QUEUE_CROWDED_THRESHOLD = 4


def _queue_color(count: int) -> tuple[int, int, int]:
    if count <= 0:
        return GREEN
    if count < QUEUE_CROWDED_THRESHOLD:
        return AMBER
    return RED


def draw_zones(
    frame: np.ndarray,
    zones: dict[str, tuple[Point, ...]],
    color: tuple[int, int, int] = CYAN,
    counts: dict[str, int] | None = None,
) -> None:
    if not zones:
        return
    overlay = frame.copy()
    for name, polygon in zones.items():
        zone_color = _queue_color(counts.get(name, 0)) if (counts is not None and name == "queue") else color
        pts = np.array([_to_int(p) for p in polygon], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], zone_color)
        cv2.polylines(frame, [pts], isClosed=True, color=zone_color, thickness=2)
        label_x, label_y = _to_int(polygon[0])
        cv2.putText(frame, name, (label_x + 6, max(label_y + 20, 18)), FONT, 0.55, zone_color, 2)
    cv2.addWeighted(overlay, ZONE_FILL_ALPHA, frame, 1.0 - ZONE_FILL_ALPHA, 0, dst=frame)


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    pad = 4
    top = max(0, y - th - pad * 2)
    bottom = top + th + pad * 2
    right = x + tw + pad * 2
    cv2.rectangle(frame, (x, top), (right, bottom), bg_color, -1)
    text_color = BLACK if sum(bg_color) > 450 else WHITE
    cv2.putText(frame, text, (x + pad, bottom - pad), FONT, 0.5, text_color, 1, cv2.LINE_AA)


def draw_people(
    frame: np.ndarray,
    people: list[TrackedPerson],
    in_zone_ids: set[int] | None = None,
    staff_ids: set[int] | None = None,
) -> None:
    staff_ids = staff_ids or set()
    # Number visible staff (Staff 1..K) and visible customers (ID 1..N) sequentially
    # so displayed numbers NEVER exceed the number of people currently present.
    visible_staff = sorted(p.track_id for p in people if p.track_id in staff_ids)
    staff_slot = {tid: idx + 1 for idx, tid in enumerate(visible_staff)}

    visible_customers = sorted(
        p.track_id
        for p in people
        if p.track_id not in staff_ids and (in_zone_ids is None or p.track_id in in_zone_ids)
    )
    customer_slot = {tid: idx + 1 for idx, tid in enumerate(visible_customers)}

    for person in people:
        is_staff = person.track_id in staff_ids
        inside = not is_staff and (in_zone_ids is None or person.track_id in in_zone_ids)

        if is_staff:
            color, label = BLUE, f"Staff {staff_slot[person.track_id]}"
        elif inside:
            color, label = GREEN, f"ID {customer_slot[person.track_id]}"
        else:
            color, label = GRAY, "Outside"

        x1, y1, x2, y2 = person.box.as_int_tuple()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        _draw_label_pill(frame, label, x1, max(y1 - 2, 16), color)
        if inside:
            cv2.circle(frame, _to_int(person.box.bottom_center), 4, YELLOW, -1)


def draw_entry_line(
    frame: np.ndarray,
    line_start: Point,
    line_end: Point,
    color: tuple[int, int, int] = YELLOW,
) -> None:
    p1, p2 = _to_int(line_start), _to_int(line_end)
    cv2.line(frame, p1, p2, color, 2)
    cv2.circle(frame, p1, 5, color, -1)
    cv2.circle(frame, p2, 5, color, -1)
    mid_x = (p1[0] + p2[0]) // 2
    mid_y = max((p1[1] + p2[1]) // 2 - 8, 16)
    cv2.putText(frame, "ENTRY", (mid_x, mid_y), FONT, 0.55, color, 2)


def draw_zone_counters(
    frame: np.ndarray,
    current_counts: dict[str, int],
    peak_counts: dict[str, int],
    staff_count: int | None = None,
    total_customers: int | None = None,
    entries: int | None = None,
    exits: int | None = None,
) -> None:
    show_line = entries is not None and exits is not None
    rows = (
        len(current_counts)
        + (1 if total_customers is not None else 0)
        + (1 if staff_count is not None else 0)
        + (1 if show_line else 0)
    )
    box_height = 16 + 30 * max(rows, 1)
    cv2.rectangle(frame, (0, 0), (310, box_height), BLACK, -1)

    row = 0
    for name, current in current_counts.items():
        peak = peak_counts.get(name, current)
        text = f"{name}: {current} (peak {peak})"
        cv2.putText(frame, text, (10, 30 + row * 30), FONT, 0.75, YELLOW, 2)
        row += 1

    if total_customers is not None:
        cv2.putText(frame, f"total: {total_customers}", (10, 30 + row * 30), FONT, 0.75, CYAN, 2)
        row += 1

    if staff_count is not None:
        cv2.putText(frame, f"staff: {staff_count}", (10, 30 + row * 30), FONT, 0.75, BLUE, 2)
        row += 1

    if show_line:
        cv2.putText(
            frame, f"in: {entries} | out: {exits}", (10, 30 + row * 30), FONT, 0.75, GREEN, 2
        )


def _to_int(point: Point) -> tuple[int, int]:
    return int(point[0]), int(point[1])
