"""End-to-end test of the pipeline using a fake tracker (no YOLO / GPU needed)."""

import pandas as pd

from src.config import Settings
from src.pipeline import run_pipeline, save_events_csv, save_occupancy_csv
from src.schemas import BoundingBox, TrackedPerson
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


def test_pipeline_samples_zone_occupancy_once_per_second(tmp_path):
    video = tmp_path / "in.mp4"
    write_dummy_video(video, frames=18, size=(100, 100))  # 10 FPS -> samples at 0s and 1s
    settings = Settings(video_source=str(video), output_path=tmp_path / "result.mp4")

    summary = run_pipeline(settings, StandingInZoneTracker())

    # At 0s the person is not trusted yet (needs 0.5s); at 1s they are.
    assert summary.occupancy == [
        (0.0, {"customers": 0, "staff": 0}),
        (1.0, {"customers": 1, "staff": 0}),
    ]

    csv_path = tmp_path / "occupancy.csv"
    save_occupancy_csv(summary, csv_path)
    assert pd.read_csv(csv_path).to_dict("list") == {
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
