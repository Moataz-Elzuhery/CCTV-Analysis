"""Distinguish staff from customers using staff counter zones + white-uniform HSV color.

Fast, zero-model heuristic (<0.1 ms per person) suitable for 24/7 CCTV:
  * Anyone whose feet enter a `staff_zone` (e.g. behind the left/right counter)
    is marked as staff (sticky for that track ID), catching suit-wearing staff too.
  * Anyone wearing a white chef uniform in the customer aisle is also marked as
    staff using per-track smoothed upper-body HSV whiteness.
"""

from __future__ import annotations

from collections import deque
from typing import Protocol

import cv2
import numpy as np

from src.config import STALE_TRACK_FRAMES
from src.schemas import BoundingBox, Point, TrackedPerson
from src.zones import point_in_polygon


class StaffClassifier(Protocol):
    def classify(
        self,
        frame: np.ndarray,
        people: list[TrackedPerson],
        frame_index: int,
    ) -> tuple[list[TrackedPerson], list[TrackedPerson]]: ...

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
    frame_height, frame_width = frame.shape[:2]
    box_width = box.x2 - box.x1
    box_height = box.y2 - box.y1
    if box_width <= 2 or box_height <= 2:
        return 0.0

    crop_left = max(0, int(box.x1 + box_width * CROP_X_START))
    crop_right = min(frame_width, int(box.x1 + box_width * CROP_X_END))
    crop_top = max(0, int(box.y1 + box_height * CROP_Y_START))
    crop_bottom = min(frame_height, int(box.y1 + box_height * CROP_Y_END))
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return 0.0

    upper_body_crop = frame[crop_top:crop_bottom, crop_left:crop_right]
    hsv_crop = cv2.cvtColor(upper_body_crop, cv2.COLOR_BGR2HSV)
    saturation = hsv_crop[:, :, 1]
    value = hsv_crop[:, :, 2]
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
        staff_zone_confirm_frames: int = 3,
    ) -> None:
        self._threshold = white_threshold
        self._smoothing = smoothing
        self._staff_zones = staff_zones or {}
        self._staff_zone_confirm_frames = max(1, staff_zone_confirm_frames)
        self._scores: dict[int, float] = {}
        self._zone_hits: dict[int, int] = {}
        self._zone_staff_ids: set[int] = set()
        self._last_seen: dict[int, int] = {}

    @property
    def staff_zones(self) -> dict[str, tuple[Point, ...]]:
        return self._staff_zones

    def set_staff_zones(self, staff_zones: dict[str, tuple[Point, ...]]) -> None:
        self._staff_zones = dict(staff_zones)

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

            in_zone_now = self._in_staff_zone(person.box.bottom_center)
            if in_zone_now:
                hits = self._zone_hits.get(tid, 0) + 1
                self._zone_hits[tid] = hits
                if hits >= self._staff_zone_confirm_frames:
                    self._zone_staff_ids.add(tid)

            ratio = white_uniform_ratio(frame, person.box)
            prev = self._scores.get(tid)
            score = ratio if prev is None else (1.0 - self._smoothing) * prev + self._smoothing * ratio
            self._scores[tid] = score

            if in_zone_now or tid in self._zone_staff_ids or score >= self._threshold:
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
            self._zone_hits.pop(track_id, None)
            self._zone_staff_ids.discard(track_id)


def _crop_with_padding(frame: np.ndarray, box: BoundingBox, padding: float = 0.05) -> np.ndarray | None:
    frame_height, frame_width = frame.shape[:2]
    box_width, box_height = box.x2 - box.x1, box.y2 - box.y1
    if box_width <= 2 or box_height <= 2:
        return None
    crop_left = max(0, int(box.x1 - box_width * padding))
    crop_top = max(0, int(box.y1 - box_height * padding))
    crop_right = min(frame_width, int(box.x2 + box_width * padding))
    crop_bottom = min(frame_height, int(box.y2 + box_height * padding))
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return None
    return frame[crop_top:crop_bottom, crop_left:crop_right]


class ModelStaffClassifier:
    """Classifies cropped people with a trained YOLO-cls model + per-track voting.

    Runs ONE batched inference call per frame for all tracked people and averages
    each track's recent `p(staff)` predictions over `vote_window` frames so the
    role stays rock-solid even during brief occlusions or awkward angles.
    """

    def __init__(
        self,
        model,
        device: str = "cpu",
        image_size: int = 128,
        threshold: float = 0.5,
        vote_window: int = 15,
        staff_zones: dict[str, tuple[Point, ...]] | None = None,
        staff_zone_confirm_frames: int = 3,
    ) -> None:
        raw_names = getattr(model, "names", {}) or {}
        class_names = {
            int(class_id): str(class_name).lower()
            for class_id, class_name in raw_names.items()
        }
        staff_indices = [
            class_id for class_id, class_name in class_names.items() if class_name == "staff"
        ]
        if not staff_indices:
            raise ValueError(f"Classifier model must have a 'staff' class; got {class_names}")

        self._model = model
        self._staff_idx = staff_indices[0]
        self._device = device
        self._image_size = image_size
        self._threshold = threshold
        self._vote_window = max(1, vote_window)
        self._staff_zones = staff_zones or {}
        self._staff_zone_confirm_frames = max(1, staff_zone_confirm_frames)

        self._votes: dict[int, deque[float]] = {}
        self._zone_hits: dict[int, int] = {}
        self._zone_staff_ids: set[int] = set()
        self._last_seen: dict[int, int] = {}

    @property
    def staff_zones(self) -> dict[str, tuple[Point, ...]]:
        return self._staff_zones

    def set_staff_zones(self, staff_zones: dict[str, tuple[Point, ...]]) -> None:
        self._staff_zones = dict(staff_zones)

    def classify(
        self,
        frame: np.ndarray,
        people: list[TrackedPerson],
        frame_index: int,
    ) -> tuple[list[TrackedPerson], list[TrackedPerson]]:
        if not people:
            self._forget_stale(frame_index)
            return [], []

        crops: list[np.ndarray] = []
        crop_people: list[TrackedPerson] = []
        in_zone_now_ids: set[int] = set()
        for person in people:
            tid = person.track_id
            self._last_seen[tid] = frame_index
            if any(point_in_polygon(person.box.bottom_center, poly) for poly in self._staff_zones.values()):
                in_zone_now_ids.add(tid)
                hits = self._zone_hits.get(tid, 0) + 1
                self._zone_hits[tid] = hits
                if hits >= self._staff_zone_confirm_frames:
                    self._zone_staff_ids.add(tid)
            crop = _crop_with_padding(frame, person.box)
            if crop is not None:
                crops.append(crop)
                crop_people.append(person)

        if crops:
            results = self._model.predict(
                crops, imgsz=self._image_size, device=self._device, verbose=False
            )
            for person, res in zip(crop_people, results):
                p_staff = float(res.probs.data[self._staff_idx].item())
                history = self._votes.setdefault(person.track_id, deque(maxlen=self._vote_window))
                history.append(p_staff)

        customers: list[TrackedPerson] = []
        staff: list[TrackedPerson] = []
        for person in people:
            tid = person.track_id
            votes = self._votes.get(tid)
            avg_p = (sum(votes) / len(votes)) if votes else 0.0
            if tid in in_zone_now_ids or tid in self._zone_staff_ids or avg_p >= self._threshold:
                staff.append(person)
            else:
                customers.append(person)

        self._forget_stale(frame_index)
        return customers, staff

    def _forget_stale(self, frame_index: int) -> None:
        cutoff = frame_index - STALE_TRACK_FRAMES
        stale_ids = [tid for tid, seen in self._last_seen.items() if seen < cutoff]
        for track_id in stale_ids:
            del self._last_seen[track_id]
            self._votes.pop(track_id, None)
            self._zone_hits.pop(track_id, None)
            self._zone_staff_ids.discard(track_id)
