"""Read frames from a video file or a live stream (e.g. an NVR's RTSP URL).

For live streams (`rtsp://`, `http://`, ...), automatically reconnects with
bounded exponential backoff whenever the camera/network drops.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FPS = 25.0
MAX_BACKOFF_SECONDS = 30.0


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

    For live streams (`://` in source), automatically attempts to reconnect on
    dropped frames until `stop_event` is set or `max_reconnect_attempts` is
    reached (`0` = unlimited retries). Local files never reconnect and stop at EOF.
    """

    def __init__(
        self,
        source: str,
        *,
        reconnect: bool = True,
        reconnect_delay_s: float = 3.0,
        max_reconnect_attempts: int = 0,
        stop_event: threading.Event | None = None,
        _capture_factory: Callable[[str], cv2.VideoCapture] = cv2.VideoCapture,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._source = source
        self._is_stream = "://" in source
        self._reconnect = reconnect and self._is_stream
        self._reconnect_delay_s = max(0.1, reconnect_delay_s)
        self._max_reconnect_attempts = max(0, max_reconnect_attempts)
        self._stop_event = stop_event
        self._capture_factory = _capture_factory
        self._sleep = _sleep

        self._capture = self._open(source)
        self.info = self._read_info()

    def frames(self) -> Iterator[np.ndarray]:
        delay = self._reconnect_delay_s
        attempts = 0

        while not self._should_stop():
            success, frame = self._capture.read()
            if success:
                delay = self._reconnect_delay_s
                attempts = 0
                yield frame
                continue

            if not self._reconnect:
                return

            attempts += 1
            if self._max_reconnect_attempts and attempts > self._max_reconnect_attempts:
                logger.error(
                    "Stream %s failed after %d reconnect attempts; stopping",
                    mask_credentials(self._source),
                    self._max_reconnect_attempts,
                )
                return

            logger.warning(
                "Stream %s dropped; reconnecting in %.1fs (attempt %d)...",
                mask_credentials(self._source),
                delay,
                attempts,
            )
            self._capture.release()
            self._wait(delay)
            if self._should_stop():
                return

            delay = min(MAX_BACKOFF_SECONDS, delay * 2.0)
            try:
                self._capture = self._open(self._source)
                logger.info("Reconnected to %s", mask_credentials(self._source))
            except (FileNotFoundError, ValueError) as exc:
                logger.warning("Reconnect failed: %s", exc)

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _should_stop(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _wait(self, seconds: float) -> None:
        if self._stop_event is not None:
            self._stop_event.wait(seconds)
        else:
            self._sleep(seconds)

    def _open(self, source: str) -> cv2.VideoCapture:
        if not self._is_stream and not Path(source).is_file():
            raise FileNotFoundError(f"Video file not found: {mask_credentials(source)}")

        capture = self._capture_factory(source)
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
