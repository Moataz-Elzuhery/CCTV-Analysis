from src.schemas import BoundingBox
from tests.test_video_io import write_dummy_video
from tools.extract_frames import extract_frames, format_yolo_label


def test_format_yolo_label_normalizes_box_coordinates():
    box = BoundingBox(100, 50, 300, 250)
    line = format_yolo_label(1, box, width=1000, height=500)
    assert line == "1 0.200000 0.300000 0.200000 0.400000"


def test_extract_frames_saves_sampled_images(tmp_path):
    video = tmp_path / "clip.mp4"
    write_dummy_video(video, frames=20, size=(64, 48))  # 10 FPS = 2 seconds
    out_dir = tmp_path / "dataset"

    saved = extract_frames(str(video), out_dir, every_seconds=0.5, max_frames=10, prelabel=False)

    assert saved == 4  # frames 0, 5, 10, 15
    assert len(list((out_dir / "images").glob("*.jpg"))) == 4
