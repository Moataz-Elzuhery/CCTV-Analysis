"""Unit tests for the offline PPE bounding-box labeler helpers."""

from pathlib import Path

from tools.label_ppe import choose_split, format_yolo_bbox


def test_format_yolo_bbox_normalizes_and_clamps():
    # Drawn bottom-right to top-left with slight out-of-bounds corner
    line = format_yolo_bbox(0, 100, 150, -10, 50, img_w=200, img_h=200)
    parts = line.split()
    assert parts[0] == "0"
    assert [round(float(v), 4) for v in parts[1:]] == [0.25, 0.5, 0.5, 0.5]


def test_choose_split_is_deterministic_and_groups_by_track():
    p1 = Path("test_tid0002_f000010.jpg")
    p2 = Path("test_tid0002_f000100.jpg")
    # Same chef track MUST always land in the same split
    assert choose_split(p1, val_ratio=0.2) == choose_split(p2, val_ratio=0.2)
    assert choose_split(p1, val_ratio=0.2) in {"train", "val"}
