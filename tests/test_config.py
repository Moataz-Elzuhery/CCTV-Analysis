from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, Settings


def test_defaults_are_used_when_nothing_is_set():
    assert Settings.from_env({}) == Settings()


def test_blank_values_keep_the_default():
    # `.env.example` ships with blank values: they must not override anything.
    blanks = {"VIDEO_SOURCE": "", "CONFIDENCE": "  ", "DEVICE": ""}
    assert Settings.from_env(blanks) == Settings()


def test_values_are_read_and_converted():
    settings = Settings.from_env(
        {"CONFIDENCE": "0.6", "IMAGE_SIZE": "960", "DEVICE": "cpu"}
    )
    assert settings.confidence == 0.6
    assert settings.image_size == 960
    assert settings.device == "cpu"


def test_stream_url_is_kept_untouched():
    url = "rtsp://user:secret@192.168.1.10:554/stream1"
    assert Settings.from_env({"VIDEO_SOURCE": url}).video_source == url


def test_relative_paths_resolve_from_project_root():
    settings = Settings.from_env({"VIDEO_SOURCE": "data/raw/cam1.mp4",
                                  "MODEL_PATH": "models/custom.pt"})
    assert settings.video_source == str(PROJECT_ROOT / "data/raw/cam1.mp4")
    assert settings.model_path == PROJECT_ROOT / "models/custom.pt"


def test_absolute_paths_are_kept(tmp_path):
    settings = Settings.from_env({"OUTPUT_PATH": str(tmp_path / "out.mp4")})
    assert settings.output_path == Path(tmp_path / "out.mp4")


def test_invalid_number_names_the_offending_variable():
    with pytest.raises(ValueError, match="CONFIDENCE"):
        Settings.from_env({"CONFIDENCE": "high"})


def test_min_track_seconds_is_converted_to_frames_for_any_fps():
    settings = Settings.from_env({"MIN_TRACK_SECONDS": "0.5"})
    assert settings.min_track_seconds == 0.5
    assert settings.min_track_frames(fps=30) == 15
    assert settings.min_track_frames(fps=10) == 5
    assert Settings(min_track_seconds=0).min_track_frames(fps=30) == 1  # never below 1


def test_entry_line_parsing_and_pixel_conversion():
    settings = Settings.from_env({"ENTRY_LINE": "0.1, 0.2, 0.8, 0.2"})
    assert settings.entry_line == ((0.1, 0.2), (0.8, 0.2))
    assert settings.entry_line_in_pixels(1000, 500) == ((100.0, 100.0), (800.0, 100.0))

    with pytest.raises(ValueError, match="ENTRY_LINE"):
        Settings.from_env({"ENTRY_LINE": "0.1,0.2,0.3"})

    with pytest.raises(ValueError, match="ENTRY_LINE"):
        Settings.from_env({"ENTRY_LINE": "0.5,0.5,0.5,0.5"})


def test_queue_zone_parsing_adds_queue_to_zones_in_pixels():
    settings = Settings.from_env({"QUEUE_ZONE": "0.1,0.2; 0.3,0.2; 0.3,0.5; 0.1,0.5"})
    assert settings.queue_zone == ((0.1, 0.2), (0.3, 0.2), (0.3, 0.5), (0.1, 0.5))
    zones_px = settings.zones_in_pixels(100, 100)
    assert "customers" in zones_px
    assert zones_px["queue"] == ((10.0, 20.0), (30.0, 20.0), (30.0, 50.0), (10.0, 50.0))

    with pytest.raises(ValueError, match="QUEUE_ZONE"):
        Settings.from_env({"QUEUE_ZONE": "0.1,0.2;0.3,0.4"})


def test_camera_config_json_overrides_zones_and_optional_fields(tmp_path):
    cfg = tmp_path / "cam_test.json"
    cfg.write_text(
        """{
            "name": "cam_test",
            "zones": {"customers": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]},
            "staff_zones": {"counter": [[0.0, 0.0], [0.1, 0.0], [0.1, 0.5], [0.0, 0.5]]},
            "queue_zone": [[0.2, 0.2], [0.4, 0.2], [0.4, 0.5], [0.2, 0.5]],
            "entry_line": [[0.1, 0.2], [0.5, 0.2]]
        }""",
        encoding="utf-8",
    )
    settings = Settings.from_env({"CAMERA_CONFIG": str(cfg)})
    assert settings.camera_config == cfg
    assert list(settings.zones.keys()) == ["customers"]
    assert list(settings.staff_zones.keys()) == ["counter"]
    assert settings.queue_zone == ((0.2, 0.2), (0.4, 0.2), (0.4, 0.5), (0.2, 0.5))
    assert settings.entry_line == ((0.1, 0.2), (0.5, 0.2))


def test_business_hours_and_heatmap_interval_env_and_json(tmp_path):
    assert Settings.from_env({"BUSINESS_HOURS": "9-2"}).business_hours == (9, 2)
    assert Settings.from_env({"BUSINESS_HOURS": "09:00-23:00"}).business_hours == (9, 23)
    assert Settings.from_env({"HEATMAP_SAVE_INTERVAL_S": "120"}).heatmap_save_interval_s == 120.0

    with pytest.raises(ValueError, match="BUSINESS_HOURS"):
        Settings.from_env({"BUSINESS_HOURS": "25-2"})

    with pytest.raises(ValueError, match="BUSINESS_HOURS"):
        Settings.from_env({"BUSINESS_HOURS": "9"})

    cfg = tmp_path / "cam_hours.json"
    cfg.write_text(
        '{"name": "cam_hours", "business_hours": [8, 23]}',
        encoding="utf-8",
    )
    assert Settings.from_env({"CAMERA_CONFIG": str(cfg)}).business_hours == (8, 23)

    cfg_str = tmp_path / "cam_hours_str.json"
    cfg_str.write_text(
        '{"name": "cam_hours_str", "business_hours": "10:00-02:00"}',
        encoding="utf-8",
    )
    assert Settings.from_env({"CAMERA_CONFIG": str(cfg_str)}).business_hours == (10, 2)
