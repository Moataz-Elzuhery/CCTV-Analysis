import cv2
import numpy as np
import pytest

from src.video_reader import VideoReader


def write_dummy_video(path, frames=5, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()


def test_reader_reports_video_info_and_yields_all_frames(tmp_path):
    video = tmp_path / "clip.mp4"
    write_dummy_video(video, frames=5)

    with VideoReader(str(video)) as reader:
        assert (reader.info.width, reader.info.height) == (64, 48)
        assert reader.info.fps == pytest.approx(10)
        assert len(list(reader.frames())) == 5


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoReader(str(tmp_path / "nope.mp4"))


def test_credentials_are_masked_in_errors_and_logs():
    from src.video_reader import mask_credentials

    masked = mask_credentials("rtsp://admin:s3cret@192.168.1.10:554/stream1")
    assert "s3cret" not in masked and "admin" not in masked
    assert masked == "rtsp://***@192.168.1.10:554/stream1"
    assert mask_credentials("data/raw/test.mp4") == "data/raw/test.mp4"  # untouched
