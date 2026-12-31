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


def test_streaming_csv_append_preserves_history_without_duplicate_header(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=12, size=(100, 100))  # 10 FPS = 1.2s
    events_csv = tmp_path / "out" / "events.csv"
    occupancy_csv = tmp_path / "out" / "occupancy.csv"
    dwell_csv = tmp_path / "out" / "dwell.csv"
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out" / "unused.mp4",
        save_video=False,
    )

    # First run writes initial rows + header
    run_pipeline(
        settings,
        _StandingCustomerTracker(),
        events_csv_path=events_csv,
        occupancy_csv_path=occupancy_csv,
        dwell_csv_path=dwell_csv,
        append_csv=True,
    )
    # Second run (simulating restart) appends rows without wiping history or repeating header
    run_pipeline(
        settings,
        _StandingCustomerTracker(),
        events_csv_path=events_csv,
        occupancy_csv_path=occupancy_csv,
        dwell_csv_path=dwell_csv,
        append_csv=True,
    )

    occ_lines = occupancy_csv.read_text(encoding="utf-8").splitlines()
    assert occ_lines[0] == "timestamp,time_s,customers,staff"
    assert sum(1 for line in occ_lines if line.startswith("timestamp,")) == 1
    occ_df = pd.read_csv(occupancy_csv)
    assert len(occ_df) == 4  # 2 rows from run 1 + 2 rows from run 2

    events_df = pd.read_csv(events_csv)
    assert len(events_df) == 2  # 1 event from run 1 + 1 event from run 2


def test_video_reader_retries_initial_rtsp_connection():
    f1 = np.zeros((48, 64, 3), dtype=np.uint8)
    captures = [
        _FakeCapture([], opened=False),  # camera offline at startup
        _FakeCapture([], opened=False),  # still offline
        _FakeCapture([f1], opened=True), # comes online on 3rd try
    ]
    sleeps: list[float] = []

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect_delay_s=0.5,
        max_reconnect_attempts=3,
        threaded=False,
        _capture_factory=lambda _: captures.pop(0) if captures else _FakeCapture([], False),
        _sleep=sleeps.append,
    ) as reader:
        got = list(reader.frames())

    assert len(got) == 1
    assert sleeps[:2] == [0.5, 1.0]


def test_video_reader_stall_watchdog_restarts_hung_stream():
    release_hung = threading.Event()
    fresh_frame = np.full((48, 64, 3), 7, dtype=np.uint8)

    class _HungCapture(_FakeCapture):
        def read(self):
            release_hung.wait(timeout=2.0)
            return False, None

    captures = [
        _HungCapture([]),             # hangs on read()
        _FakeCapture([fresh_frame]),  # restarted capture returns fresh frame
    ]
    stop = threading.Event()

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect=True,
        reconnect_delay_s=0.1,
        stall_timeout_s=0.2,
        threaded=True,
        stop_event=stop,
        _capture_factory=lambda _: captures.pop(0) if captures else _FakeCapture([], False),
    ) as reader:
        gen = reader.frames_with_index()
        _, frame = next(gen)
        assert int(frame[0, 0, 0]) == 7
        stop.set()
        release_hung.set()


def test_streaming_csv_append_rejects_mismatched_header(tmp_path):
    import pytest
    from src.csv_sinks import StreamingOccupancyWriter

    occ_csv = tmp_path / "occupancy.csv"
    with StreamingOccupancyWriter(occ_csv, ["customers"], include_line_counts=False, append=True) as w:
        w.write(0.0, {"customers": 1, "staff": 0})

    # Reopening with new columns (queue or entries/exits) must raise instead of corrupting CSV
    with pytest.raises(ValueError, match="header mismatch"):
        with StreamingOccupancyWriter(occ_csv, ["customers", "queue"], append=True):
            pass


def test_video_reader_watchdog_does_not_fire_during_reconnect_backoff():
    f1 = np.full((48, 64, 3), 9, dtype=np.uint8)
    factory_calls = 0

    class _DroppingThenRecovering(_FakeCapture):
        def __init__(self, frames):
            super().__init__(frames)

    def factory(_source):
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls == 1:
            return _DroppingThenRecovering([])  # immediately drops -> triggers backoff
        return _DroppingThenRecovering([f1])

    def slow_sleep(_seconds: float):
        # Longer than stall_timeout_s=0.1: watchdog must NOT fire during reconnect sleep!
        time.sleep(0.25)

    stop = threading.Event()
    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect=True,
        reconnect_delay_s=0.05,
        stall_timeout_s=0.1,
        threaded=True,
        stop_event=stop,
        _capture_factory=factory,
        _sleep=slow_sleep,
    ) as reader:
        gen = reader.frames_with_index()
        _, frame = next(gen)
        assert int(frame[0, 0, 0]) == 9
        stop.set()

    assert factory_calls == 2  # exactly 1 initial + 1 reconnect, NO competing watchdog open


def test_resolve_output_stem_keeps_live_stream_separate_from_local_default(tmp_path):
    from pathlib import Path
    from src.main import _resolve_output_stem

    default_out = tmp_path / "tracked_video.mp4"
    # Local run keeps default
    assert _resolve_output_stem(default_out, is_stream=False, camera_config=None, explicit_output=False) == default_out
    # Live stream uses camera config stem or 'live' so local runs don't overwrite it
    assert _resolve_output_stem(default_out, is_stream=True, camera_config=Path("configs/cameras/cam04.json"), explicit_output=False) == tmp_path / "cam04.mp4"
    assert _resolve_output_stem(default_out, is_stream=True, camera_config=None, explicit_output=False) == tmp_path / "live.mp4"
    # Explicit --output is always respected
    custom = tmp_path / "custom.mp4"
    assert _resolve_output_stem(custom, is_stream=True, camera_config=Path("configs/cameras/cam04.json"), explicit_output=True) == custom


def test_video_reader_treats_none_or_empty_frame_as_drop_and_reconnects():
    valid_frame = np.full((48, 64, 3), 5, dtype=np.uint8)
    empty_frame = np.empty((0, 0, 3), dtype=np.uint8)

    class _CorruptCapture(_FakeCapture):
        def __init__(self, items):
            super().__init__([])
            self._items = list(items)

        def read(self):
            self.read_calls += 1
            if self._items:
                return self._items.pop(0)
            return False, None

    captures = [
        _CorruptCapture([(True, None)]),
        _CorruptCapture([(True, empty_frame)]),
        _FakeCapture([valid_frame]),
    ]
    sleeps: list[float] = []

    with VideoReader(
        "rtsp://user:pass@10.0.0.5:554/stream1",
        reconnect_delay_s=0.5,
        max_reconnect_attempts=2,
        threaded=False,
        _capture_factory=lambda _: captures.pop(0) if captures else _FakeCapture([], False),
        _sleep=sleeps.append,
    ) as reader:
        got = list(reader.frames())

    assert len(got) == 1
    assert int(got[0][0, 0, 0]) == 5
    assert sleeps[:2] == [0.5, 1.0]


def test_pipeline_saves_heatmap_periodically_during_run(tmp_path, monkeypatch):
    from src.heatmap import HeatmapAccumulator

    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=20, size=(100, 100))  # 10 FPS = 2.0s
    heatmap_path = tmp_path / "out" / "heatmap.png"
    save_calls: list[int] = []
    real_save = HeatmapAccumulator.save

    def _spy_save(self, output_path, background=None):
        save_calls.append(self.samples)
        return real_save(self, output_path, background=background)

    monkeypatch.setattr(HeatmapAccumulator, "save", _spy_save)
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out" / "unused.mp4",
        save_video=False,
    )
    run_pipeline(
        settings,
        _StandingCustomerTracker(),
        heatmap_path=heatmap_path,
        heatmap_save_interval_s=0.5,
    )

    # Periodic saves during loop + final save in finally
    assert len(save_calls) >= 3
    assert heatmap_path.exists()
    img = cv2.imread(str(heatmap_path))
    assert img is not None and img.shape[:2] == (100, 100)
