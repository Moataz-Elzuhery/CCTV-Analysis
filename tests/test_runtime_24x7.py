"""Unit tests for Phase-4 24/7 runtime features:
auto-reconnect, streaming CSV sinks, bounded memory, graceful stop, and rotating logs.
"""

from datetime import datetime
import threading
import time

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
        self.read_calls = 0
        self.grab_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        self.read_calls += 1
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def grab(self) -> bool:
        self.grab_calls += 1
        if self._frames:
            self._frames.pop(0)
            return True
        return False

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
        threaded=False,
        _capture_factory=factory,
        _sleep=sleeps.append,
    ) as reader:
        got = list(reader.frames())

    assert len(got) == 2
    assert sleeps[:2] == [1.0, 2.0]  # exponential backoff


def test_video_reader_threaded_keeps_latest_frame_and_drops_stale():
    """On a live stream, a slow consumer receives the newest frame rather than stale buffered ones."""
    frames = [np.full((48, 64, 3), i, dtype=np.uint8) for i in range(6)]
    first_delivered = threading.Event()
    release_rest = threading.Event()

    class _PacedCapture(_FakeCapture):
        def read(self):
            if len(self._frames) < 6:
                release_rest.wait(timeout=2.0)
            return super().read()

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect=False,
        threaded=True,
        _capture_factory=lambda _: _PacedCapture(frames),
    ) as reader:
        gen = reader.frames_with_index()
        seq0, f0 = next(gen)
        assert seq0 == 0 and int(f0[0, 0, 0]) == 0

        # Let the background thread race ahead through frames 1..5 while consumer is "busy"
        release_rest.set()
        time.sleep(0.05)

        remaining = list(gen)
        # Consumer must get the latest frame (value 5) and have skipped intermediate frames
        assert remaining
        last_seq, last_frame = remaining[-1]
        assert last_seq == 5 and int(last_frame[0, 0, 0]) == 5
        assert len(remaining) < 5


def test_video_reader_uses_grab_for_skipped_frames(tmp_path):
    dummy_file = tmp_path / "local.mp4"
    dummy_file.write_bytes(b"")
    frames = [np.full((48, 64, 3), i, dtype=np.uint8) for i in range(9)]
    cap = _FakeCapture(frames)

    with VideoReader(str(dummy_file), _capture_factory=lambda _: cap) as reader:
        got = list(reader.frames_with_index(stride=3))

    assert [idx for idx, _ in got] == [0, 3, 6]
    assert [int(f[0, 0, 0]) for _, f in got] == [0, 3, 6]
    assert cap.grab_calls == 6
    assert cap.read_calls == 4  # 3 decoded frames + 1 final EOF read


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

    # All rows were streamed directly to disk with real ISO-8601 timestamps
    events_df = pd.read_csv(events_csv)
    assert list(events_df.columns) == ["timestamp", "frame_index", "zone", "count", "time_s"]
    assert all(datetime.fromisoformat(ts) for ts in events_df["timestamp"])
    assert list(events_df["zone"]) == ["customers"]
    assert list(events_df["count"]) == [1]

    occ_df = pd.read_csv(occupancy_csv)
    assert list(occ_df.columns) == ["timestamp", "time_s", "customers", "staff"]
    assert all(datetime.fromisoformat(ts) for ts in occ_df["timestamp"])
    assert occ_df[["time_s", "customers", "staff"]].to_dict("list") == {
        "time_s": [0.0, 1.0],
        "customers": [0, 1],
        "staff": [0, 0],
    }


def test_setup_logging_creates_rotating_log_file(tmp_path):
    log_file = setup_logging(tmp_path / "logs")
    assert log_file is not None
    assert log_file.exists()
