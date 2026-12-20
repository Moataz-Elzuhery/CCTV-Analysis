"""Unit tests for Phase-4 24/7 runtime features:
auto-reconnect, streaming CSV sinks, bounded memory, graceful stop, and rotating logs.
"""

import threading

import cv2
import numpy as np
import pandas as pd

from src.config import Settings
from src.logging_setup import setup_logging
from src.pipeline import run_pipeline
from src.schemas import BoundingBox, TrackedPerson
from src.video_reader import VideoReader
from tests.test_video_io import write_dummy_video


class _FakeCapture:
    """Simulates a VideoCapture that yields `frames` then drops."""

    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return 25.0
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 64.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 48.0
        return 0.0

    def release(self) -> None:
        self.released = True


def test_video_reader_reconnects_automatically_on_flaky_rtsp():
    f1 = np.zeros((48, 64, 3), dtype=np.uint8)
    f2 = np.ones((48, 64, 3), dtype=np.uint8)
    captures = [
        _FakeCapture([f1]),        # initial connection yields 1 frame then drops
        _FakeCapture([], False),   # first reconnect fails
        _FakeCapture([f2]),        # second reconnect succeeds and yields 1 frame
    ]
    sleeps: list[float] = []

    def factory(_source: str):
        return captures.pop(0) if captures else _FakeCapture([], False)

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect_delay_s=1.0,
        max_reconnect_attempts=2,
        _capture_factory=factory,
        _sleep=sleeps.append,
    ) as reader:
        got = list(reader.frames())

    assert len(got) == 2
    assert sleeps[:2] == [1.0, 2.0]  # exponential backoff


def test_video_reader_exits_cleanly_when_stop_event_is_set():
    stop = threading.Event()
    f1 = np.zeros((48, 64, 3), dtype=np.uint8)

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect_delay_s=5.0,
        stop_event=stop,
        _capture_factory=lambda _: _FakeCapture([f1]),
    ) as reader:
        gen = reader.frames()
        assert next(gen) is f1
        stop.set()
        assert list(gen) == []


class _StandingCustomerTracker:
    def track(self, frame):
        return [TrackedPerson(7, BoundingBox(40, 20, 60, 50), 0.9)]


def test_pipeline_24x7_streams_csvs_with_bounded_memory(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=20, size=(100, 100))  # 10 FPS = 2 seconds
    events_csv = tmp_path / "out" / "events.csv"
    occupancy_csv = tmp_path / "out" / "occupancy.csv"
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out" / "unused.mp4",
        save_video=False,
    )

    summary = run_pipeline(
        settings,
        _StandingCustomerTracker(),
        events_csv_path=events_csv,
        occupancy_csv_path=occupancy_csv,
        keep_history=False,
    )

    # Bounded RAM: in-memory history lists remain empty
    assert summary.events == []
    assert summary.occupancy == []
    assert summary.unique_track_ids == {}
    assert summary.peak_counts == {"customers": 1}

    # All rows were streamed directly to disk
    events_df = pd.read_csv(events_csv)
    assert list(events_df["zone"]) == ["customers"]
    assert list(events_df["count"]) == [1]

    occ_df = pd.read_csv(occupancy_csv)
    assert occ_df.to_dict("list") == {"time_s": [0.0, 1.0], "customers": [0, 1], "staff": [0, 0]}


def test_setup_logging_creates_rotating_log_file(tmp_path):
    log_file = setup_logging(tmp_path / "logs")
    assert log_file is not None
    assert log_file.exists()
