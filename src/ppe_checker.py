"""Staff PPE compliance checker (gloves, mask, hair_cover) for food-safety monitoring.

Wraps any YOLO detection model trained on PPE classes (positive like `gloves`, `mask`,
`hair_cover`/`hairnet`/`cap` and/or explicit negative like `no_gloves`, `no_mask`,
`no_hair_cover`). Runs only on cropped staff boxes and debounces missing items over
`violation_after_s` seconds before emitting `OperationalIssue` records routed to
`department="food_safety"`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.schemas import BoundingBox, OperationalIssue, TrackedPerson

REQUIRED_ITEMS = ("gloves", "mask", "hair_cover")
MIN_CROP_SIZE_PX = 4

_CLASS_ALIASES: dict[str, tuple[str, bool]] = {
    # model_class_name -> (canonical_item_name, is_item_present)
    "gloves": ("gloves", True),
    "glove": ("gloves", True),
    "no_gloves": ("gloves", False),
    "no-gloves": ("gloves", False),
    "no_glove": ("gloves", False),
    "mask": ("mask", True),
    "face_mask": ("mask", True),
    "no_mask": ("mask", False),
    "no-mask": ("mask", False),
    "hair_cover": ("hair_cover", True),
    "hairnet": ("hair_cover", True),
    "cap": ("hair_cover", True),
    "chef_hat": ("hair_cover", True),
    "no_hair_cover": ("hair_cover", False),
    "no_hairnet": ("hair_cover", False),
    "no-hairnet": ("hair_cover", False),
    "no_cap": ("hair_cover", False),
}


@dataclass(frozen=True)
class PPEDetection:
    """Single detected PPE box mapped back to full-frame pixel coordinates."""

    box: BoundingBox
    item: str        # "gloves" | "mask" | "hair_cover"
    confidence: float
    is_missing: bool


@dataclass(frozen=True)
class StaffPPEStatus:
    """Latest PPE state for one tracked staff member (for live overlay drawing)."""

    track_id: int
    missing_items: tuple[str, ...]
    detections: tuple[PPEDetection, ...]


@dataclass
class _OpenViolation:
    started_at: str
    last_seen_at: str
    start_time_seconds: float
    last_seen_seconds: float


def _crop_person_with_origin(
    frame: np.ndarray,
    person_box: BoundingBox,
    padding_ratio: float = 0.08,
) -> tuple[np.ndarray, int, int] | None:
    """Crop a person's region from `frame` and return `(crop_image, crop_left, crop_top)`."""
    frame_height, frame_width = frame.shape[:2]
    box_width = person_box.x2 - person_box.x1
    box_height = person_box.y2 - person_box.y1
    if box_width <= MIN_CROP_SIZE_PX or box_height <= MIN_CROP_SIZE_PX:
        return None

    crop_left = max(0, int(person_box.x1 - box_width * padding_ratio))
    crop_top = max(0, int(person_box.y1 - box_height * padding_ratio))
    crop_right = min(frame_width, int(person_box.x2 + box_width * padding_ratio))
    crop_bottom = min(frame_height, int(person_box.y2 + box_height * padding_ratio))
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return None

    crop_image = frame[crop_top:crop_bottom, crop_left:crop_right]
    return crop_image, crop_left, crop_top


class PPEChecker:
    """Checks each tracked staff member for required PPE and emits debounced issues.

    Occlusion forgiveness:
    - Once an item (e.g. gloves/mask/hair_cover) is positively detected on a tracked
      staff member, temporary disappearance caused by turning away or counter occlusion
      is ignored for `seen_grace_s` seconds (unless an explicit negative class such as
      `no_mask` is detected).
    - A red violation overlay is only shown in `last_statuses` once a missing item has
      remained missing for at least `violation_after_s` seconds.
    """

    def __init__(
        self,
        model,
        *,
        device: str = "cpu",
        confidence: float = 0.35,
        image_size: int = 320,
        required_items: tuple[str, ...] = REQUIRED_ITEMS,
        violation_after_s: float = 10.0,
        seen_grace_s: float = 20.0,
    ) -> None:
        self._model = model
        self._device = device
        self._confidence = confidence
        self._image_size = image_size
        self._required_items = required_items
        self._violation_after_s = max(0.0, violation_after_s)
        self._seen_grace_s = max(0.0, seen_grace_s)

        raw_names = getattr(model, "names", {}) or {}
        self._class_names: dict[int, str] = {
            int(class_id): str(class_name).strip().lower()
            for class_id, class_name in raw_names.items()
        }
        self._items_with_negative_class: set[str] = {
            canonical_item
            for class_name in self._class_names.values()
            if class_name in _CLASS_ALIASES
            for canonical_item, is_present in [_CLASS_ALIASES[class_name]]
            if not is_present
        }
        self._items_with_positive_class: set[str] = {
            canonical_item
            for class_name in self._class_names.values()
            if class_name in _CLASS_ALIASES
            for canonical_item, is_present in [_CLASS_ALIASES[class_name]]
            if is_present
        }

        # Maps (track_id, item_name) -> currently open violation span
        self._open_violations: dict[tuple[int, str], _OpenViolation] = {}
        # Maps (track_id, item_name) -> last time_s positively detected (occlusion grace)
        self._last_seen_item: dict[tuple[int, str], float] = {}
        self.last_statuses: dict[int, StaffPPEStatus] = {}
        self.total_checks: int = 0
        self.compliant_checks: int = 0
        self.violation_count: int = 0

    @property
    def compliance_rate_pct(self) -> float:
        if self.total_checks == 0:
            return 100.0
        return round((self.compliant_checks / self.total_checks) * 100.0, 1)

    def _parse_model_result(
        self,
        result,
        crop_left: int = 0,
        crop_top: int = 0,
    ) -> tuple[set[str], set[str], list[PPEDetection]]:
        """Extract positive items, explicit negative items, and full-frame detection boxes."""
        detected_boxes = getattr(result, "boxes", None)
        present_items: set[str] = set()
        explicitly_missing_items: set[str] = set()
        detections: list[PPEDetection] = []

        if detected_boxes is not None and detected_boxes.cls is not None:
            class_ids = detected_boxes.cls.int().cpu().tolist()
            coords_tensor = getattr(detected_boxes, "xyxy", None)
            conf_tensor = getattr(detected_boxes, "conf", None)
            box_coords_list = (
                coords_tensor.cpu().tolist() if coords_tensor is not None else [None] * len(class_ids)
            )
            confidences = (
                conf_tensor.cpu().tolist() if conf_tensor is not None else [1.0] * len(class_ids)
            )

            for class_id, box_coords, confidence in zip(class_ids, box_coords_list, confidences):
                raw_label = self._class_names.get(class_id, "")
                alias_entry = _CLASS_ALIASES.get(raw_label)
                if alias_entry is None:
                    continue

                canonical_item, is_present = alias_entry
                if is_present:
                    present_items.add(canonical_item)
                else:
                    explicitly_missing_items.add(canonical_item)

                if box_coords is not None:
                    local_left, local_top, local_right, local_bottom = box_coords
                    detections.append(
                        PPEDetection(
                            box=BoundingBox(
                                local_left + crop_left,
                                local_top + crop_top,
                                local_right + crop_left,
                                local_bottom + crop_top,
                            ),
                            item=canonical_item,
                            confidence=float(confidence),
                            is_missing=not is_present,
                        )
                    )

        return present_items, explicitly_missing_items, detections

    def _prune_stale_memory(self, time_s: float) -> None:
        """Keep `_last_seen_item` memory bounded on continuous 24/7 streams."""
        retention_s = max(self._seen_grace_s * 3.0, 120.0)
        expired_keys = [
            key
            for key, seen_time_s in self._last_seen_item.items()
            if (time_s - seen_time_s) > retention_s
        ]
        for key in expired_keys:
            del self._last_seen_item[key]

    def check(
        self,
        frame: np.ndarray,
        staff: list[TrackedPerson],
        *,
        time_s: float,
        timestamp: str,
    ) -> list[OperationalIssue]:
        """Run PPE detection on every staff crop and return newly closed violation issues."""
        self._prune_stale_memory(time_s)
        if not staff:
            self.last_statuses = {}
            return self._close_violations(list(self._open_violations.keys()))

        crop_images: list[np.ndarray] = []
        crop_metadata: list[tuple[TrackedPerson, int, int]] = []
        for person in staff:
            cropped = _crop_person_with_origin(frame, person.box)
            if cropped is not None:
                crop_image, crop_left, crop_top = cropped
                crop_images.append(crop_image)
                crop_metadata.append((person, crop_left, crop_top))

        if not crop_images:
            self.last_statuses = {}
            return self._close_violations(list(self._open_violations.keys()))

        predictions = self._model.predict(
            crop_images,
            conf=self._confidence,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )

        active_violation_keys: set[tuple[int, str]] = set()
        latest_statuses: dict[int, StaffPPEStatus] = {}

        for (person, crop_left, crop_top), prediction in zip(crop_metadata, predictions):
            present_items, explicitly_missing_items, detections = self._parse_model_result(
                prediction,
                crop_left=crop_left,
                crop_top=crop_top,
            )

            # Update occlusion-grace memory for positively detected items, and clear it
            # immediately if an explicit negative class (e.g. `no_mask`) is seen.
            for item_name in present_items:
                self._last_seen_item[(person.track_id, item_name)] = time_s
            for item_name in explicitly_missing_items:
                self._last_seen_item.pop((person.track_id, item_name), None)

            missing_items: set[str] = set()
            for item_name in self._required_items:
                if item_name in explicitly_missing_items:
                    missing_items.add(item_name)
                elif item_name in self._items_with_positive_class and item_name not in present_items:
                    last_seen_s = self._last_seen_item.get((person.track_id, item_name))
                    is_within_grace = (
                        last_seen_s is not None and (time_s - last_seen_s) <= self._seen_grace_s
                    )
                    if not is_within_grace:
                        missing_items.add(item_name)

            self.total_checks += 1
            if not missing_items:
                self.compliant_checks += 1
                latest_statuses[person.track_id] = StaffPPEStatus(
                    track_id=person.track_id,
                    missing_items=(),
                    detections=tuple(detections),
                )
                continue

            confirmed_missing: list[str] = []
            for item_name in sorted(missing_items):
                violation_key = (person.track_id, item_name)
                active_violation_keys.add(violation_key)
                open_span = self._open_violations.get(violation_key)
                if open_span is None:
                    open_span = _OpenViolation(
                        started_at=timestamp,
                        last_seen_at=timestamp,
                        start_time_seconds=time_s,
                        last_seen_seconds=time_s,
                    )
                    self._open_violations[violation_key] = open_span
                else:
                    open_span.last_seen_at = timestamp
                    open_span.last_seen_seconds = time_s

                # Only show the red violation overlay once debounced past `violation_after_s`.
                elapsed_missing_s = time_s - open_span.start_time_seconds
                if elapsed_missing_s >= self._violation_after_s:
                    confirmed_missing.append(item_name)

            latest_statuses[person.track_id] = StaffPPEStatus(
                track_id=person.track_id,
                missing_items=tuple(confirmed_missing),
                detections=tuple(detections),
            )

        self.last_statuses = latest_statuses
        resolved_keys = [
            violation_key
            for violation_key in self._open_violations
            if violation_key not in active_violation_keys
        ]
        return self._close_violations(resolved_keys)

    def flush(self) -> list[OperationalIssue]:
        """Close all still-open violation spans (call at end of video / shutdown)."""
        return self._close_violations(list(self._open_violations.keys()))

    def _close_violations(self, violation_keys: list[tuple[int, str]]) -> list[OperationalIssue]:
        emitted_issues: list[OperationalIssue] = []
        for violation_key in violation_keys:
            span = self._open_violations.pop(violation_key)
            duration_seconds = round(max(0.0, span.last_seen_seconds - span.start_time_seconds), 2)
            if duration_seconds < self._violation_after_s:
                continue

            track_id, item_name = violation_key
            severity = "critical" if item_name in ("gloves", "mask") else "warning"
            self.violation_count += 1
            emitted_issues.append(
                OperationalIssue(
                    issue_type="ppe_violation",
                    department="food_safety",
                    severity=severity,
                    started_at=span.started_at,
                    ended_at=span.last_seen_at,
                    duration_s=duration_seconds,
                    details=f"Staff #{track_id} missing {item_name} for {duration_seconds:.1f}s",
                )
            )
        return emitted_issues
