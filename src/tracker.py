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
        self._class_names: dict[int, str] = {int(k): str(v).lower() for k, v in names.items()}
        self._custom_roles = "staff" in self._class_names.values()
        if self._custom_roles:
            logger.info("Custom staff/customer model detected: %s", self._class_names)

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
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

        ids = boxes.id.int().cpu().tolist()
        xyxys = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        if self._custom_roles and boxes.cls is not None:
            cls_ids = boxes.cls.int().cpu().tolist()
            return [
                TrackedPerson(
                    track_id,
                    BoundingBox(*xyxy),
                    confidence,
                    role="staff" if self._class_names.get(cls_id) == "staff" else "customer",
                )
                for track_id, xyxy, confidence, cls_id in zip(ids, xyxys, confs, cls_ids)
            ]

        return [
            TrackedPerson(track_id, BoundingBox(*xyxy), confidence)
            for track_id, xyxy, confidence in zip(ids, xyxys, confs)
        ]
