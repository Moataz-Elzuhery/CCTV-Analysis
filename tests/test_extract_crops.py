import numpy as np

from src.config import Settings
from src.schemas import BoundingBox, TrackedPerson
from tests.test_video_io import write_dummy_video
from tools.extract_crops import crop_person, extract_crops


def test_crop_person_rejects_tiny_boxes_and_pads_valid_boxes():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    assert crop_person(frame, BoundingBox(10, 10, 20, 30), min_width=32, min_height=48) is None

    crop = crop_person(frame, BoundingBox(50, 50, 110, 150), padding=0.05)
    assert crop is not None
    assert crop.shape[0] > 100 and crop.shape[1] > 60


class _TwoPeopleTracker:
    def track(self, frame):
        return [
            TrackedPerson(1, BoundingBox(40, 20, 90, 90), 0.9),  # customer in dark frame
            TrackedPerson(2, BoundingBox(100, 20, 150, 90), 0.9),  # second customer
        ]


def test_extract_crops_respects_per_track_limit_and_gap(tmp_path):
    video = tmp_path / "clip.mp4"
    write_dummy_video(video, frames=30, size=(200, 120))  # 10 FPS = 3 seconds
    out_dir = tmp_path / "crops"
    settings = Settings(
        video_source=str(video),
        min_track_seconds=0.1,
        staff_zones={},  # empty so both go to customer/
    )

    counts = extract_crops(
        video_source=str(video),
        output_dir=out_dir,
        tracker=_TwoPeopleTracker(),
        settings=settings,
        every_seconds_per_track=1.0,
        max_per_track=2,
    )

    assert counts == {"staff": 0, "customer": 4}  # 2 tracks * max 2 crops each
    assert len(list((out_dir / "customer").glob("*.jpg"))) == 4


def test_extract_crops_staff_only_saves_flat_for_ppe_labeling(tmp_path):
    video = tmp_path / "clip.mp4"
    write_dummy_video(video, frames=20, size=(200, 120))  # 10 FPS = 2 seconds
    out_dir = tmp_path / "ppe_raw"
    settings = Settings(
        video_source=str(video),
        min_track_seconds=0.1,
        # Track 1 (feet at x=65, y=90) is inside staff_zone; track 2 (feet at x=125, y=90) is outside
        staff_zones={"counter": ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))},
    )

    counts = extract_crops(
        video_source=str(video),
        output_dir=out_dir,
        tracker=_TwoPeopleTracker(),
        settings=settings,
        every_seconds_per_track=1.0,
        max_per_track=2,
        staff_only=True,
        padding=0.10,
    )

    assert counts == {"staff": 2, "customer": 0}
    assert not (out_dir / "staff").exists()
    assert not (out_dir / "customer").exists()
    assert len(list(out_dir.glob("*.jpg"))) == 2
