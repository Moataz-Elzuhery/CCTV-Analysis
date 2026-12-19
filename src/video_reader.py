"""Read frames from a video file or a live stream (e.g. an NVR's RTSP URL)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FPS = 25.0


def mask_credentials(source: str) -> str:
    """rtsp://user:pass@host/x -> rtsp://***@host/x (safe to log)."""
    return re.sub(r"://[^@/]+@", "://***@", source)


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    total_frames: int  # <= 0 for live streams


class VideoReader:
    """Context manager that yields frames and always releases the capture.

    Example:
        with VideoReader("data/raw/test.mp4") as reader:
            for frame in reader.frames():
                ...
    """

    def __init__(self, source: str) -> None:
        self._source = source
        self._capture = self._open(source)
        self.info = self._read_info()

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            success, frame = self._capture.read()
            if not success:
                return
            yield frame

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @staticmethod
    def _open(source: str) -> cv2.VideoCapture:
        is_stream = "://" in source
        if not is_stream and not Path(source).is_file():
            raise FileNotFoundError(f"Video file not found: {mask_credentials(source)}")

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise ValueError(f"Cannot open video source: {mask_credentials(source)}")
        return capture

    def _read_info(self) -> VideoInfo:
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        info = VideoInfo(
            fps=fps if fps > 0 else DEFAULT_FPS,
            width=int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            total_frames=int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        logger.info(
            "Opened %s | %.1f FPS | %dx%d | %d frames",
            mask_credentials(self._source), info.fps, info.width, info.height, info.total_frames,
        )
        return info
