"""Extract diverse frames from a CCTV video for training a custom customer/staff model.

Optionally pre-labels every person in YOLO format (0=customer, 1=staff) using the
current model + staff heuristic so you only fix mistakes in Roboflow/CVAT instead
of drawing every box from scratch.

Usage:
    python -m tools.extract_frames --video data/raw/test.mp4 --every 2 --max 250 --prelabel
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT, Settings, resolve_device
from src.detector import PERSON_CLASS_ID, load_yolo_model
from src.schemas import BoundingBox, TrackedPerson
from src.staff_classifier import UniformStaffClassifier
from src.video_reader import VideoReader

CLASSES = ("customer", "staff")


def format_yolo_label(class_id: int, box: BoundingBox, width: int, height: int) -> str:
    """Convert pixel `BoundingBox` to a normalized YOLO label line."""
    center_x = ((box.x1 + box.x2) / 2.0) / width
    center_y = ((box.y1 + box.y2) / 2.0) / height
    norm_width = (box.x2 - box.x1) / width
    norm_height = (box.y2 - box.y1) / height
    return f"{class_id} {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"


def extract_frames(
    video_source: str,
    output_dir: Path,
    every_seconds: float = 2.0,
    max_frames: int = 250,
    prelabel: bool = False,
    settings: Settings | None = None,
) -> int:
    """Sample frames from `video_source` every `every_seconds`, optionally writing YOLO pre-labels."""
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    if prelabel:
        labels_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    model = None
    classifier = None
    device = "cpu"
    cfg = settings or Settings.from_env()
    if prelabel:
        device = resolve_device(cfg.device)
        model = load_yolo_model(cfg.model_path)

    saved = 0
    stem = Path(video_source).stem if "://" not in video_source else "stream"

    with VideoReader(video_source) as reader:
        info = reader.info
        stride = max(1, round(info.fps * every_seconds))
        if prelabel:
            staff_zones_px = cfg.staff_zones_in_pixels(info.width, info.height)
            classifier = UniformStaffClassifier(
                white_threshold=cfg.staff_white_threshold,
                smoothing=1.0,  # independent frames -> no temporal smoothing
                staff_zones=staff_zones_px,
            )

        for frame_index, frame in enumerate(reader.frames()):
            if frame_index % stride != 0:
                continue

            name = f"{stem}_f{frame_index:06d}"
            cv2.imwrite(str(images_dir / f"{name}.jpg"), frame)

            if prelabel and model is not None and classifier is not None:
                result = model.predict(
                    source=frame,
                    classes=[PERSON_CLASS_ID],
                    conf=cfg.confidence,
                    iou=cfg.iou,
                    imgsz=cfg.image_size,
                    device=device,
                    verbose=False,
                )[0]
                lines: list[str] = []
                if result.boxes is not None:
                    people = [
                        TrackedPerson(i, BoundingBox(*xyxy), conf)
                        for i, (xyxy, conf) in enumerate(
                            zip(
                                result.boxes.xyxy.cpu().tolist(),
                                result.boxes.conf.cpu().tolist(),
                            )
                        )
                    ]
                    customers, staff = classifier.classify(frame, people, frame_index=0)
                    for person in customers:
                        lines.append(format_yolo_label(0, person.box, info.width, info.height))
                    for person in staff:
                        lines.append(format_yolo_label(1, person.box, info.width, info.height))
                (labels_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")

            saved += 1
            if saved >= max_frames:
                break

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract training frames (+ optional YOLO pre-labels)")
    parser.add_argument("--video", required=True, help="source video file")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "dataset")
    parser.add_argument("--every", type=float, default=2.0, help="seconds between saved frames")
    parser.add_argument("--max", type=int, default=250, help="maximum frames to extract")
    parser.add_argument("--prelabel", action="store_true", help="auto-generate YOLO labels (0=customer, 1=staff)")
    args = parser.parse_args()

    count = extract_frames(
        video_source=args.video,
        output_dir=args.out,
        every_seconds=args.every,
        max_frames=args.max,
        prelabel=args.prelabel,
    )
    print(f"Saved {count} frames to {args.out}")


if __name__ == "__main__":
    main()
