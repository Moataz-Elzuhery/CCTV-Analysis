"""Person detection (single frame, no tracking) on top of Ultralytics YOLO."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.schemas import BoundingBox, Detection

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0  # COCO class index for "person"


def load_yolo_model(model_path: Path):
    """Load YOLO weights once. Missing weights are downloaded automatically."""
    from ultralytics import YOLO  # imported lazily: heavy, and not needed by tests

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Loading model: %s", model_path)
    return YOLO(str(model_path))


class PersonDetector:
    """Finds people in one frame. Use `PersonTracker` when you need IDs."""

    def __init__(self, model, confidence: float, image_size: int, device: str) -> None:
        self._model = model
        self._confidence = confidence
        self._image_size = image_size
        self._device = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect people in a single frame without assigning cross-frame track IDs."""
        result = self._model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=self._confidence,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )[0]

        if result.boxes is None:
            return []

        return [
            Detection(BoundingBox(*box_coords), confidence)
            for box_coords, confidence in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
            )
        ]
