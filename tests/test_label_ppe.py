"""Unit tests for the offline PPE bounding-box labeler helpers."""

from pathlib import Path

from tools.label_ppe import choose_split, format_yolo_bbox, load_existing_yolo_boxes


def test_format_yolo_bbox_normalizes_and_clamps():
    # Drawn bottom-right to top-left with slight out-of-bounds corner
    line = format_yolo_bbox(0, 100, 150, -10, 50, image_width=200, image_height=200)
    parts = line.split()
    assert parts[0] == "0"
    assert [round(float(value), 4) for value in parts[1:]] == [0.25, 0.5, 0.5, 0.5]


def test_load_existing_yolo_boxes_restores_pixel_coordinates(tmp_path):
    label_file = tmp_path / "chef.txt"
    label_file.write_text("0 0.250000 0.500000 0.500000 0.500000\n", encoding="utf-8")

    restored = load_existing_yolo_boxes(label_file, image_width=200, image_height=200)
    assert restored == [(0, 0.0, 50.0, 100.0, 150.0)]
    assert load_existing_yolo_boxes(tmp_path / "missing.txt", 200, 200) == []


def test_choose_split_is_deterministic_and_groups_by_track():
    first_crop = Path("test_tid0002_f000010.jpg")
    second_crop = Path("test_tid0002_f000100.jpg")
    # Same chef track MUST always land in the same split
    assert choose_split(first_crop, val_ratio=0.2) == choose_split(second_crop, val_ratio=0.2)
    assert choose_split(first_crop, val_ratio=0.2) in {"train", "val"}
