"""End-to-end test of the pipeline using a fake tracker (no YOLO / GPU needed)."""

from datetime import datetime

import numpy as np
import pandas as pd

from src.config import Settings
from src.pipeline import run_pipeline, save_events_csv, save_occupancy_csv
from src.schemas import BoundingBox, TrackedPerson
from src.staff_classifier import ModelStaffClassifier
from tests.test_video_io import write_dummy_video


class StandingInZoneTracker:
    """Pretends one person (ID 7) stands inside the default customer zone."""

    def track(self, frame):
        box = BoundingBox(40, 20, 60, 50)  # feet at (50, 50) -> (0.5, 0.5)
        return [TrackedPerson(7, box, 0.9)]


def test_pipeline_counts_zone_occupancy_and_writes_outputs(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=18, size=(100, 100))
    settings = Settings(video_source=str(video), output_path=tmp_path / "out" / "result.mp4")

    summary = run_pipeline(settings, StandingInZoneTracker())

    assert summary.frames_processed == 18
    assert summary.peak_counts == {"customers": 1}
    assert summary.unique_track_ids == {"customers": {7}}
    assert settings.output_path.exists()

    csv_path = tmp_path / "out" / "events.csv"
    save_events_csv(summary, csv_path)
    events = pd.read_csv(csv_path)
    assert list(events["zone"]) == ["customers"]
    assert list(events["count"]) == [1]
    assert "timestamp" in events.columns
    assert datetime.fromisoformat(events["timestamp"].iloc[0])


def test_pipeline_samples_zone_occupancy_once_per_second(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=18, size=(100, 100))  # 10 FPS -> samples at 0s and 1s
    settings = Settings(video_source=str(video), output_path=tmp_path / "result.mp4")

    summary = run_pipeline(settings, StandingInZoneTracker())

    # At 0s the person is not trusted yet (needs 0.5s); at 1s they are.
    assert [(s.time_s, s.counts) for s in summary.occupancy] == [
        (0.0, {"customers": 0, "staff": 0}),
        (1.0, {"customers": 1, "staff": 0}),
    ]
    assert all(datetime.fromisoformat(s.timestamp) for s in summary.occupancy)

    csv_path = tmp_path / "occupancy.csv"
    save_occupancy_csv(summary, csv_path)
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["timestamp", "time_s", "customers", "staff"]
    assert all(datetime.fromisoformat(ts) for ts in df["timestamp"])
    assert df[["time_s", "customers", "staff"]].to_dict("list") == {
        "time_s": [0.0, 1.0],
        "customers": [0, 1],
        "staff": [0, 0],
    }


def test_pipeline_frame_skipping_and_no_video(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=20, size=(100, 100))  # 10 FPS
    output_video = tmp_path / "should_not_exist.mp4"
    settings = Settings(
        video_source=str(video),
        output_path=output_video,
        process_fps=5.0,  # stride 2 -> 10 processed frames
        save_video=False,
    )

    summary = run_pipeline(settings, StandingInZoneTracker())

    assert summary.frames_processed == 10
    assert summary.peak_counts == {"customers": 1}
    assert not output_video.exists()


class CustomRoleTracker:
    """Simulates a trained 2-class model returning explicit customer and staff roles."""

    def track(self, frame):
        return [
            TrackedPerson(1, BoundingBox(40, 20, 60, 50), 0.9, role="customer"),
            TrackedPerson(2, BoundingBox(45, 20, 65, 50), 0.9, role="staff"),
        ]


def test_pipeline_uses_custom_model_roles_directly(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=10, size=(100, 100))
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out.mp4",
        save_video=False,
    )

    summary = run_pipeline(settings, CustomRoleTracker())

    assert summary.peak_counts == {"customers": 1}
    assert summary.peak_staff == 1
    assert summary.unique_track_ids == {"customers": {1}}


class _AlwaysCustomerClsModel:
    """Simulates a staff_cls.pt model that predicts p(staff)=0.0 for everyone (e.g. dark suit)."""

    names = {0: "customer", 1: "staff"}

    def predict(self, crops, imgsz=128, device="cpu", verbose=False):
        class _Probs:
            data = np.array([1.0, 0.0], dtype=np.float32)

        class _Res:
            probs = _Probs()

        return [_Res() for _ in crops]


class _BehindCounterTracker:
    """Person stands inside DEFAULT_STAFF_ZONES['left_counter'] (feet at (10, 50))."""

    def track(self, frame):
        return [TrackedPerson(42, BoundingBox(2, 10, 18, 50), 0.9)]


def test_pipeline_injects_staff_zones_into_model_staff_classifier(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=10, size=(100, 100))
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out.mp4",
        save_video=False,
    )
    # Created without staff_zones, exactly like src/main.py does before opening the video
    classifier = ModelStaffClassifier(model=_AlwaysCustomerClsModel())

    summary = run_pipeline(settings, _BehindCounterTracker(), staff_classifier=classifier)

    assert summary.peak_staff == 1
    assert summary.peak_counts == {"customers": 0}


class _CrossingTracker:
    """Customer (ID 10) walks down across y=30 (entry) then back up (exit);
    Staff (ID 20) also crosses y=30 and must be ignored by the entry counter."""

    def __init__(self):
        self._step = 0

    def track(self, frame):
        # y moves: 15 (frames 0..4) -> 55 (frames 5..9) -> 15 (frames 10..14)
        if self._step < 5:
            y2 = 15
        elif self._step < 10:
            y2 = 55
        else:
            y2 = 15
        self._step += 1
        return [
            TrackedPerson(10, BoundingBox(40, y2 - 10, 60, y2), 0.9, role="customer"),
            TrackedPerson(20, BoundingBox(70, y2 - 10, 85, y2), 0.9, role="staff"),
        ]


def test_pipeline_entry_line_counts_only_customers_and_streams_csv(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=15, size=(100, 100))  # 10 FPS
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out.mp4",
        min_track_seconds=0.1,  # confirmed after 1 frame
        entry_line=((0.0, 0.30), (1.0, 0.30)),
        save_video=False,
    )
    occupancy_csv = tmp_path / "occupancy.csv"
    crossings_csv = tmp_path / "crossings.csv"

    summary = run_pipeline(
        settings,
        _CrossingTracker(),
        occupancy_csv_path=occupancy_csv,
        line_events_csv_path=crossings_csv,
    )

    assert summary.entries == 1
    assert summary.exits == 1
    assert [e.direction.value for e in summary.line_events] == ["entry", "exit"]
    assert all(e.track_id == 10 for e in summary.line_events)

    crossings_df = pd.read_csv(crossings_csv)
    assert list(crossings_df.columns) == ["timestamp", "frame_index", "track_id", "direction", "time_s"]
    assert list(crossings_df["direction"]) == ["entry", "exit"]
    assert list(crossings_df["track_id"]) == [10, 10]
    assert all(datetime.fromisoformat(ts) for ts in crossings_df["timestamp"])

    occ_df = pd.read_csv(occupancy_csv)
    assert list(occ_df.columns) == ["timestamp", "time_s", "customers", "staff", "entries", "exits"]
    assert occ_df["entries"].iloc[-1] == 1
    assert occ_df["exits"].iloc[-1] == 1


def test_pipeline_records_dwell_and_queue_zone_csv(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=25, size=(100, 100))  # 10 FPS -> 2.5s
    settings = Settings(
        video_source=str(video),
        output_path=tmp_path / "out.mp4",
        min_track_seconds=0.1,
        queue_zone=((0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)),
        save_video=False,
    )
    occupancy_csv = tmp_path / "occupancy.csv"
    dwell_csv = tmp_path / "dwell.csv"

    summary = run_pipeline(
        settings,
        StandingInZoneTracker(),
        occupancy_csv_path=occupancy_csv,
        dwell_csv_path=dwell_csv,
        min_dwell_s=1.0,
    )

    assert summary.peak_counts["customers"] == 1
    assert summary.peak_counts["queue"] == 1
    assert summary.total_customers == 1
    assert summary.dwell_visits == 2  # one visit in customers, one in queue
    assert summary.avg_dwell_s >= 2.0

    dwell_df = pd.read_csv(dwell_csv)
    assert set(dwell_df["zone"]) == {"customers", "queue"}
    assert all(dwell_df["track_id"] == 7)
    assert all(dwell_df["duration_s"] >= 2.0)

    occ_df = pd.read_csv(occupancy_csv)
    assert "queue" in occ_df.columns
    assert occ_df["queue"].max() == 1
