"""Person tracking: gives every person a stable ID across frames (BoT-SORT / ByteTrack)."""

from __future__ import annotations

import logging

import numpy as np

from src.detector import PERSON_CLASS_ID
from src.schemas import BoundingBox, TrackedPerson

logger = logging.getLogger(__name__)


class PersonTracker:
    """Wraps Ultralytics' built-in tracker.

    Keeps state between calls, so create ONE instance per video/stream.
    Automatically detects whether the loaded YOLO weights are a custom
    `customer` / `staff` model or a standard COCO model.
    """

    def __init__(
        self,
        model,
        confidence: float,
        image_size: int,
        device: str,
        tracker_config: str = "bytetrack.yaml",
        iou: float = 0.5,
    ) -> None:
        self._model = model
        self._confidence = confidence
        self._image_size = image_size
        self._device = device
        self._tracker_config = tracker_config
        self._iou = iou

        names = getattr(model, "names", {}) or {}
        self._class_names: dict[int, str] = {
            int(class_id): str(class_name).lower()
            for class_id, class_name in names.items()
        }
        self._custom_roles = "staff" in self._class_names.values()
        if self._custom_roles:
            logger.info("Custom staff/customer model detected: %s", self._class_names)

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        """Track people across frames using `persist=True` to preserve IDs.

        Uses COCO class `person` (index 0) by default, or keeps custom
        `staff` / `customer` roles directly when loaded from a custom model.
        """
        track_kwargs = {
            "source": frame,
            "persist": True,  # keep tracker state between frames
            "tracker": self._tracker_config,
            "conf": self._confidence,
            "iou": self._iou,
            "imgsz": self._image_size,
            "device": self._device,
            "verbose": False,
        }
        if not self._custom_roles:
            track_kwargs["classes"] = [PERSON_CLASS_ID]

        result = self._model.track(**track_kwargs)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:  # nobody confirmed this frame
            return []

        track_ids = boxes.id.int().cpu().tolist()
        boxes_xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        if self._custom_roles and boxes.cls is not None:
            class_ids = boxes.cls.int().cpu().tolist()
            return [
                TrackedPerson(
                    track_id,
                    BoundingBox(*box_coords),
                    confidence,
                    role="staff" if self._class_names.get(class_id) == "staff" else "customer",
                )
                for track_id, box_coords, confidence, class_id in zip(
                    track_ids, boxes_xyxy, confidences, class_ids
                )
            ]

        return [
            TrackedPerson(track_id, BoundingBox(*box_coords), confidence)
            for track_id, box_coords, confidence in zip(track_ids, boxes_xyxy, confidences)
        ]
