"""Staff PPE compliance checker (gloves, mask, hair_cover) for food-safety monitoring.

Wraps any YOLO detection model trained on PPE classes (positive like `gloves`, `mask`,
`hair_cover`/`hairnet`/`cap` and/or explicit negative like `no_gloves`, `no_mask`,
`no_hair_cover`). Runs only on cropped staff boxes (low overhead) and debounces missing
items over `violation_after_s` seconds before emitting `OperationalIssue` records
routed to `department="food_safety"`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.schemas import BoundingBox, OperationalIssue, TrackedPerson

REQUIRED_ITEMS = ("gloves", "mask", "hair_cover")

_CLASS_ALIASES: dict[str, tuple[str, bool]] = {
    # alias -> (canonical_item, is_present)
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


@dataclass
class _OpenViolation:
    started_at: str
    last_at: str
    start_time_s: float
    last_time_s: float


def _crop_box(frame: np.ndarray, box: BoundingBox, padding: float = 0.08) -> np.ndarray | None:
    h, w = frame.shape[:2]
    bw, bh = box.x2 - box.x1, box.y2 - box.y1
    if bw <= 4 or bh <= 4:
        return None
    x1 = max(0, int(box.x1 - bw * padding))
    y1 = max(0, int(box.y1 - bh * padding))
    x2 = min(w, int(box.x2 + bw * padding))
    y2 = min(h, int(box.y2 + bh * padding))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


class PPEChecker:
    """Checks each tracked staff member for required PPE and emits debounced issues."""

    def __init__(
        self,
        model,
        *,
        device: str = "cpu",
        confidence: float = 0.35,
        image_size: int = 320,
        required_items: tuple[str, ...] = REQUIRED_ITEMS,
        violation_after_s: float = 10.0,
    ) -> None:
        self._model = model
        self._device = device
        self._confidence = confidence
        self._image_size = image_size
        self._required_items = required_items
        self._violation_after_s = max(0.0, violation_after_s)

        names = {int(k): str(v).strip().lower() for k, v in (getattr(model, "names", {}) or {}).items()}
        self._class_names = names
        self._item_has_negative: set[str] = {
            canonical
            for raw in names.values()
            if raw in _CLASS_ALIASES
            for canonical, is_present in [_CLASS_ALIASES[raw]]
            if not is_present
        }
        self._item_has_positive: set[str] = {
            canonical
            for raw in names.values()
            if raw in _CLASS_ALIASES
            for canonical, is_present in [_CLASS_ALIASES[raw]]
            if is_present
        }

        # (track_id, item) -> open missing-PPE span
        self._open: dict[tuple[int, str], _OpenViolation] = {}
        self.total_checks: int = 0
        self.compliant_checks: int = 0
        self.violation_count: int = 0

    @property
    def compliance_rate_pct(self) -> float:
        if self.total_checks == 0:
            return 100.0
        return round((self.compliant_checks / self.total_checks) * 100.0, 1)

    def _missing_items_from_result(self, result) -> set[str]:
        boxes = getattr(result, "boxes", None)
        present: set[str] = set()
        explicit_missing: set[str] = set()
        if boxes is not None and boxes.cls is not None:
            for cls_id in boxes.cls.int().cpu().tolist():
                raw = self._class_names.get(cls_id, "")
                alias = _CLASS_ALIASES.get(raw)
                if alias is None:
                    continue
                canonical, is_present = alias
                if is_present:
                    present.add(canonical)
                else:
                    explicit_missing.add(canonical)

        missing: set[str] = set()
        for item in self._required_items:
            if item in explicit_missing:
                missing.add(item)
            elif item in self._item_has_positive and item not in present:
                missing.add(item)
        return missing

    def check(
        self,
        frame: np.ndarray,
        staff: list[TrackedPerson],
        *,
        time_s: float,
        timestamp: str,
    ) -> list[OperationalIssue]:
        if not staff:
            return []

        crops: list[np.ndarray] = []
        valid_staff: list[TrackedPerson] = []
        for person in staff:
            crop = _crop_box(frame, person.box)
            if crop is not None:
                crops.append(crop)
                valid_staff.append(person)
        if not crops:
            return []

        results = self._model.predict(
            crops,
            conf=self._confidence,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )

        active_keys: set[tuple[int, str]] = set()
        for person, res in zip(valid_staff, results):
            missing = self._missing_items_from_result(res)
            self.total_checks += 1
            if not missing:
                self.compliant_checks += 1
                continue
            for item in missing:
                key = (person.track_id, item)
                active_keys.add(key)
                span = self._open.get(key)
                if span is None:
                    self._open[key] = _OpenViolation(
                        started_at=timestamp,
                        last_at=timestamp,
                        start_time_s=time_s,
                        last_time_s=time_s,
                    )
                else:
                    span.last_at = timestamp
                    span.last_time_s = time_s

        # Close any violation whose staff member is now compliant or left the frame
        resolved_keys = [k for k in self._open if k not in active_keys]
        return self._close_keys(resolved_keys)

    def flush(self) -> list[OperationalIssue]:
        return self._close_keys(list(self._open.keys()))

    def _close_keys(self, keys: list[tuple[int, str]]) -> list[OperationalIssue]:
        issues: list[OperationalIssue] = []
        for key in keys:
            span = self._open.pop(key)
            duration_s = round(max(0.0, span.last_time_s - span.start_time_s), 2)
            if duration_s < self._violation_after_s:
                continue
            track_id, item = key
            severity = "critical" if item in ("gloves", "mask") else "warning"
            self.violation_count += 1
            issues.append(
                OperationalIssue(
                    issue_type="ppe_violation",
                    department="food_safety",
                    severity=severity,
                    started_at=span.started_at,
                    ended_at=span.last_at,
                    duration_s=duration_s,
                    details=f"Staff #{track_id} missing {item} for {duration_s:.1f}s",
                )
            )
        return issues
