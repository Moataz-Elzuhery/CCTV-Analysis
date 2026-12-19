"""Distinguish staff from customers using staff counter zones + white-uniform HSV color.

Fast, zero-model heuristic (<0.1 ms per person) suitable for 24/7 CCTV:
  * Anyone whose feet enter a `staff_zone` (e.g. behind the left/right counter)
    is marked as staff (sticky for that track ID), catching suit-wearing staff too.
  * Anyone wearing a white chef uniform in the customer aisle is also marked as
    staff using per-track smoothed upper-body HSV whiteness.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config import STALE_TRACK_FRAMES
from src.schemas import BoundingBox, Point, TrackedPerson
from src.zones import point_in_polygon

# HSV thresholds for white / off-white chef uniforms under warm indoor shop lighting.
MAX_WHITE_SATURATION = 115
MIN_WHITE_VALUE = 120

# Upper-body crop ratios (head/cap + jacket, trimmed horizontally to skip background).
CROP_Y_START = 0.05
CROP_Y_END = 0.58
CROP_X_START = 0.20
CROP_X_END = 0.80


def white_uniform_ratio(frame: np.ndarray, box: BoundingBox) -> float:
    """Fraction of pixels in the person's upper body that look white/off-white."""
    frame_h, frame_w = frame.shape[:2]
    bw = box.x2 - box.x1
    bh = box.y2 - box.y1
    if bw <= 2 or bh <= 2:
        return 0.0

    x1 = max(0, int(box.x1 + bw * CROP_X_START))
    x2 = min(frame_w, int(box.x1 + bw * CROP_X_END))
    y1 = max(0, int(box.y1 + bh * CROP_Y_START))
    y2 = min(frame_h, int(box.y1 + bh * CROP_Y_END))
    if x2 <= x1 or y2 <= y1:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    white_mask = (saturation <= MAX_WHITE_SATURATION) & (value >= MIN_WHITE_VALUE)
    return float(np.mean(white_mask))


class UniformStaffClassifier:
    """Splits tracked people into `(customers, staff)` with per-track smoothing.

    Keep ONE instance per video/stream (it remembers each track's smoothed score).
    """

    def __init__(
        self,
        white_threshold: float = 0.40,
        smoothing: float = 0.25,
        staff_zones: dict[str, tuple[Point, ...]] | None = None,
    ) -> None:
        self._threshold = white_threshold
        self._smoothing = smoothing
        self._staff_zones = staff_zones or {}
        self._scores: dict[int, float] = {}
        self._zone_staff_ids: set[int] = set()
        self._last_seen: dict[int, int] = {}

    def classify(
        self,
        frame: np.ndarray,
        people: list[TrackedPerson],
        frame_index: int,
    ) -> tuple[list[TrackedPerson], list[TrackedPerson]]:
        """Return `(customers, staff)` for the current frame."""
        customers: list[TrackedPerson] = []
        staff: list[TrackedPerson] = []

        for person in people:
            tid = person.track_id
            self._last_seen[tid] = frame_index

            if self._in_staff_zone(person.box.bottom_center):
                self._zone_staff_ids.add(tid)

            ratio = white_uniform_ratio(frame, person.box)
            prev = self._scores.get(tid)
            score = ratio if prev is None else (1.0 - self._smoothing) * prev + self._smoothing * ratio
            self._scores[tid] = score

            if tid in self._zone_staff_ids or score >= self._threshold:
                staff.append(person)
            else:
                customers.append(person)

        self._forget_stale(frame_index)
        return customers, staff

    def _in_staff_zone(self, feet: Point) -> bool:
        return any(point_in_polygon(feet, poly) for poly in self._staff_zones.values())

    def _forget_stale(self, frame_index: int) -> None:
        cutoff = frame_index - STALE_TRACK_FRAMES
        stale_ids = [tid for tid, seen in self._last_seen.items() if seen < cutoff]
        for track_id in stale_ids:
            del self._last_seen[track_id]
            self._scores.pop(track_id, None)
            self._zone_staff_ids.discard(track_id)
