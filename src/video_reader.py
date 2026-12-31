"""Read frames from a video file or a live stream (e.g. an NVR's RTSP URL).

For live streams (`rtsp://`, `http://`, ...):
  * Automatically reconnects with bounded exponential backoff on dropped streams.
  * Runs a background reader thread by default that continuously drains the
    capture buffer and keeps only the latest frame, preventing accumulated lag
    when inference is slower than camera FPS.

For local video files:
  * Reads sequentially and uses `capture.grab()` (no full frame decode) to skip
    intermediate frames when `stride > 1`.
"""

from __future__ import annotations

import logging
import os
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
DEFAULT_STALL_TIMEOUT_S = 15.0
DEFAULT_RTSP_FFMPEG_OPTIONS = "rtsp_transport;tcp|stimeout;5000000"


def mask_credentials(source: str) -> str:
    """rtsp://user:pass@host/x -> rtsp://***@host/x (safe to log)."""
    return re.sub(r"://[^@/]+@", "://***@", source)


def _is_valid_frame(success: bool, frame: object) -> bool:
    """Reject empty or None frames returned by corrupted RTSP packets."""
    return bool(success and frame is not None and getattr(frame, "size", 0) > 0)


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
    reached (`0` = unlimited retries), and uses a background latest-frame thread
    by default (`threaded=True`) so the stream never falls behind real time.
    Local files never reconnect, run sequentially (`threaded=False`), and stop
    at EOF.
    """

    def __init__(
        self,
        source: str,
        *,
        reconnect: bool = True,
        reconnect_delay_s: float = 3.0,
        max_reconnect_attempts: int = 0,
        stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S,
        threaded: bool | None = None,
        stop_event: threading.Event | None = None,
        _capture_factory: Callable[[str], cv2.VideoCapture] = cv2.VideoCapture,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._source = source
        self._is_stream = "://" in source
        self._reconnect = reconnect and self._is_stream
        self._reconnect_delay_s = max(0.1, reconnect_delay_s)
        self._max_reconnect_attempts = max(0, max_reconnect_attempts)
        self._stall_timeout_s = max(0.0, stall_timeout_s)
        self._threaded = self._is_stream if threaded is None else threaded
        self._stop_event = stop_event
        self._capture_factory = _capture_factory
        self._sleep = _sleep

        self._closed = threading.Event()
        self._cond = threading.Condition()
        self._latest_frame: tuple[int, np.ndarray] | None = None
        self._latest_seq = -1
        self._generation = 0
        self._reconnecting = False
        self._last_frame_mono = time.monotonic()
        self._reader_done = False
        self._reader_thread: threading.Thread | None = None

        self._capture = self._open_with_retry(source)
        self.info = (
            self._read_info()
            if self._capture is not None
            else VideoInfo(DEFAULT_FPS, 0, 0, 0)
        )

    @property
    def is_stream(self) -> bool:
        return self._is_stream

    def frames(self, stride: int = 1) -> Iterator[np.ndarray]:
        """Yield frames. For local files with `stride > 1`, skipped frames use `grab()`."""
        for _, frame in self.frames_with_index(stride=stride):
            yield frame

    def frames_with_index(self, stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
        """Yield `(frame_index, frame)` pairs.

        * Sequential mode (local files): `stride > 1` skips intermediate frames
          via `grab()` without decoding them, preserving exact `frame_index`.
        * Threaded mode (live streams): a background thread drains the stream
          continuously and yields the latest `(seq, frame)` whenever the
          consumer is ready.
        """
        if self._capture is None:
            return
        if self._threaded:
            yield from self._iter_threaded()
        else:
            yield from self._iter_sequential(max(1, stride))

    def _iter_sequential(self, stride: int) -> Iterator[tuple[int, np.ndarray]]:
        delay = self._reconnect_delay_s
        attempts = 0
        frame_index = 0

        while not self._should_stop():
            success, frame = self._capture.read()
            if _is_valid_frame(success, frame):
                delay = self._reconnect_delay_s
                attempts = 0
                yield frame_index, frame
                frame_index += 1

                if stride > 1:
                    for _ in range(stride - 1):
                        if self._should_stop():
                            return
                        if not self._grab_frame():
                            if not self._reconnect:
                                return
                            break
                        frame_index += 1
                continue

            if not self._reconnect:
                return

            attempts += 1
            reopened = self._reconnect_capture(delay, attempts)
            if reopened is None:
                return
            self._capture = reopened
            delay = min(MAX_BACKOFF_SECONDS, delay * 2.0)

    def _start_reader_thread(self, generation: int, capture: cv2.VideoCapture) -> None:
        self._reader_done = False
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(generation, capture),
            name=f"remas-video-reader-{generation}",
            daemon=True,
        )
        self._reader_thread.start()

    def _iter_threaded(self) -> Iterator[tuple[int, np.ndarray]]:
        if self._reader_thread is None and self._capture is not None:
            self._last_frame_mono = time.monotonic()
            self._start_reader_thread(self._generation, self._capture)

        last_seq = -1
        while True:
            stalled = False
            with self._cond:
                while (
                    self._latest_seq == last_seq
                    and not self._reader_done
                    and not self._should_stop()
                ):
                    if (
                        self._reconnect
                        and not self._reconnecting
                        and self._stall_timeout_s > 0
                        and (time.monotonic() - self._last_frame_mono) >= self._stall_timeout_s
                    ):
                        stalled = True
                        break
                    wait_s = 0.1
                    if self._reconnect and self._stall_timeout_s > 0:
                        wait_s = min(0.1, self._stall_timeout_s)
                    self._cond.wait(timeout=wait_s)

                if self._should_stop():
                    return

                if stalled:
                    self._generation += 1
                    new_gen = self._generation
                    self._latest_frame = None
                elif self._latest_seq > last_seq and self._latest_frame is not None:
                    seq, frame = self._latest_frame
                    self._latest_frame = None
                    last_seq = seq
                    self._last_frame_mono = time.monotonic()
                elif self._reader_done:
                    return
                else:
                    continue

            if stalled:
                # Never call release() on the old capture from this thread while the
                # retired worker may still be blocked inside read(). The retired worker
                # releases its own capture safely once read() returns or times out.
                logger.warning(
                    "Stream %s stalled for %.1fs; retiring stuck reader and restarting...",
                    mask_credentials(self._source),
                    self._stall_timeout_s,
                )
                new_cap = self._open_with_retry(self._source)
                if new_cap is None:
                    return
                with self._cond:
                    if self._generation != new_gen or self._should_stop():
                        new_cap.release()
                        return
                    self._capture = new_cap
                    self._last_frame_mono = time.monotonic()
                    self._start_reader_thread(new_gen, new_cap)
                continue

            yield seq, frame

    def _reader_loop(self, generation: int, capture: cv2.VideoCapture) -> None:
        delay = self._reconnect_delay_s
        attempts = 0
        seq = self._latest_seq + 1
        current_cap = capture

        try:
            while not self._should_stop() and self._generation == generation:
                success, frame = current_cap.read()
                if self._generation != generation:
                    return
                if _is_valid_frame(success, frame):
                    delay = self._reconnect_delay_s
                    attempts = 0
                    with self._cond:
                        if self._generation != generation:
                            return
                        self._latest_frame = (seq, frame)
                        self._latest_seq = seq
                        self._last_frame_mono = time.monotonic()
                        self._cond.notify_all()
                    seq += 1
                    continue

                if not self._reconnect:
                    return

                attempts += 1
                with self._cond:
                    if self._generation != generation:
                        return
                    self._reconnecting = True
                try:
                    new_cap = self._reconnect_capture(delay, attempts, generation, current_cap)
                finally:
                    with self._cond:
                        if self._generation == generation:
                            self._reconnecting = False
                            self._last_frame_mono = time.monotonic()
                if new_cap is None:
                    return
                current_cap = new_cap
                with self._cond:
                    if self._generation != generation:
                        current_cap.release()
                        current_cap = None
                        return
                    self._capture = current_cap
                delay = min(MAX_BACKOFF_SECONDS, delay * 2.0)
        finally:
            if current_cap is not None and generation != self._generation:
                current_cap.release()
            with self._cond:
                if self._generation == generation:
                    self._reader_done = True
                    self._cond.notify_all()

    def _reconnect_capture(
        self,
        delay: float,
        attempts: int,
        generation: int | None = None,
        current_cap: cv2.VideoCapture | None = None,
    ) -> cv2.VideoCapture | None:
        """Close current capture, wait `delay` seconds, and try reopening.

        Returns the new capture (or keeps `current_cap` if reopen failed temporarily),
        or None if we should stop trying (max attempts exceeded, stopped, or retired).
        """
        cap = current_cap if current_cap is not None else self._capture
        if self._max_reconnect_attempts and attempts > self._max_reconnect_attempts:
            logger.error(
                "Stream %s failed after %d reconnect attempts; stopping",
                mask_credentials(self._source),
                self._max_reconnect_attempts,
            )
            return None

        logger.warning(
            "Stream %s dropped; reconnecting in %.1fs (attempt %d)...",
            mask_credentials(self._source),
            delay,
            attempts,
        )
        if cap is not None:
            cap.release()
        self._wait(delay)
        if self._should_stop() or (generation is not None and self._generation != generation):
            return None

        try:
            reopened = self._open(self._source)
            logger.info("Reconnected to %s", mask_credentials(self._source))
            return reopened
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Reconnect failed: %s", exc)
            return cap

    def _grab_frame(self) -> bool:
        grab = getattr(self._capture, "grab", None)
        if callable(grab):
            return bool(grab())
        ok, _ = self._capture.read()
        return bool(ok)

    def close(self) -> None:
        self._closed.set()
        with self._cond:
            self._generation += 1
            self._cond.notify_all()
        thread_still_alive = False
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)
            thread_still_alive = self._reader_thread.is_alive()
        if self._capture is not None and not thread_still_alive:
            self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _should_stop(self) -> bool:
        return self._closed.is_set() or (
            self._stop_event is not None and self._stop_event.is_set()
        )

    def _wait(self, seconds: float) -> None:
        if self._stop_event is None and self._sleep is not time.sleep:
            self._sleep(seconds)
            return

        deadline = time.monotonic() + seconds
        while not self._should_stop():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._closed.wait(min(0.1, remaining))

    def _open_with_retry(self, source: str) -> cv2.VideoCapture | None:
        """Open source; for live streams with reconnect enabled, retry on startup outage."""
        delay = self._reconnect_delay_s
        attempts = 0
        while not self._should_stop():
            try:
                return self._open(source)
            except ValueError as exc:
                if not self._reconnect:
                    raise
                attempts += 1
                if self._max_reconnect_attempts and attempts > self._max_reconnect_attempts:
                    logger.error(
                        "Cannot open stream %s after %d startup attempts; giving up",
                        mask_credentials(source),
                        self._max_reconnect_attempts,
                    )
                    raise
                logger.warning(
                    "Stream %s unavailable at startup (%s); retrying in %.1fs (attempt %d)...",
                    mask_credentials(source),
                    exc,
                    delay,
                    attempts,
                )
                self._wait(delay)
                delay = min(MAX_BACKOFF_SECONDS, delay * 2.0)
        return None

    def _open(self, source: str) -> cv2.VideoCapture:
        if not self._is_stream and not Path(source).is_file():
            raise FileNotFoundError(f"Video file not found: {mask_credentials(source)}")
        if self._is_stream and source.lower().startswith("rtsp://"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", DEFAULT_RTSP_FFMPEG_OPTIONS)

        capture = self._capture_factory(source)
        if not capture.isOpened():
            raise ValueError(f"Cannot open video source: {mask_credentials(source)}")
        if self._is_stream and hasattr(capture, "set"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
