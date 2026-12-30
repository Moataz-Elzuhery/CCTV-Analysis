import numpy as np
import pytest

from tools.pick_points import PointPicker, load_frame, to_fractions


def blank_frame(width=2000, height=1000):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_clicks_on_a_shrunk_preview_map_back_to_original_pixels():
    picker = PointPicker(blank_frame(2000, 1000))  # preview is scaled to 0.64
    assert picker.scale == pytest.approx(0.64)
    picker.click(640, 320)
    assert picker.points_px == [(1000, 500)]


def test_small_frames_are_not_upscaled():
    assert PointPicker(blank_frame(640, 480)).scale == 1.0


def test_picker_stops_accepting_after_max_points_and_supports_undo():
    picker = PointPicker(blank_frame(), max_points=2)
    picker.click(10, 10)
    picker.click(20, 20)
    picker.click(30, 30)  # ignored
    assert picker.is_full and len(picker.points_px) == 2
    picker.undo()
    assert len(picker.points_px) == 1 and not picker.is_full


def test_fractions_are_relative_to_frame_size():
    assert to_fractions([(1000, 500), (0, 1000)], 2000, 1000) == [(0.5, 0.5), (0.0, 1.0)]


def test_render_returns_preview_sized_image():
    picker = PointPicker(blank_frame(2000, 1000))
    picker.click(100, 100)
    assert picker.render().shape == (640, 1280, 3)


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_frame(str(tmp_path / "nope.mp4"))


def test_corrupt_image_raises_value_error(tmp_path):
    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"not-a-valid-image")
    with pytest.raises(ValueError, match="Cannot read image"):
        load_frame(str(bad_img))
