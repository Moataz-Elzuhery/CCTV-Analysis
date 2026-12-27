"""Extract cropped person images for training a Phase-3 staff/customer classifier.

Pre-sorts crops into `<out>/staff/` and `<out>/customer/` using the current
heuristic so ~80% are already in the right folder. You simply review the two
folders in File Explorer and drag misclassified crops into the right folder.

Limits crops per track (e.g. 1 crop every 1.5s, max 6 per person) so someone
standing still doesn't flood the dataset with identical frames.

Usage:
    python -m tools.extract_crops --video data/raw/test.mp4 --out data/crops
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

from src.config import PROJECT_ROOT, Settings, resolve_device
from src.detector import load_yolo_model
from src.pipeline import Tracker
from src.schemas import BoundingBox
from src.staff_classifier import ModelStaffClassifier, StaffClassifier, UniformStaffClassifier
from src.track_filter import TrackConfirmer
from src.tracker import PersonTracker
from src.video_reader import VideoReader


def crop_person(
    frame: np.ndarray,
    box: BoundingBox,
    padding: float = 0.05,
    min_width: int = 32,
    min_height: int = 48,
) -> np.ndarray | None:
    """Return a padded crop of `box`, or None if the box is too small."""
    frame_height, frame_width = frame.shape[:2]
    box_width = box.x2 - box.x1
    box_height = box.y2 - box.y1
    if box_width < min_width or box_height < min_height:
        return None

    padding_x = box_width * padding
    padding_y = box_height * padding
    crop_left = max(0, int(box.x1 - padding_x))
    crop_top = max(0, int(box.y1 - padding_y))
    crop_right = min(frame_width, int(box.x2 + padding_x))
    crop_bottom = min(frame_height, int(box.y2 + padding_y))
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return None
    return frame[crop_top:crop_bottom, crop_left:crop_right]


def extract_crops(
    video_source: str,
    output_dir: Path,
    tracker: Tracker,
    settings: Settings,
    every_seconds_per_track: float = 1.5,
    max_per_track: int = 6,
    min_width: int = 32,
    min_height: int = 48,
    *,
    staff_only: bool = False,
    padding: float = 0.05,
    staff_classifier: StaffClassifier | None = None,
) -> dict[str, int]:
    """Run tracking on `video_source` and save person crops.

    When `staff_only=True`, saves ONLY confirmed staff crops flat into `output_dir`
    (ready to upload straight to Roboflow / LabelImg for PPE labeling).
    """
    if staff_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        staff_dir = output_dir
        customer_dir = output_dir
    else:
        staff_dir = output_dir / "staff"
        customer_dir = output_dir / "customer"
        staff_dir.mkdir(parents=True, exist_ok=True)
        customer_dir.mkdir(parents=True, exist_ok=True)

    counts = {"staff": 0, "customer": 0}
    saved_per_track: dict[int, int] = {}
    last_saved_frame: dict[int, int] = {}
    stem = Path(video_source).stem if "://" not in video_source else "stream"

    with VideoReader(video_source) as reader:
        info = reader.info
        stride = (
            max(1, round(info.fps / settings.process_fps))
            if 0 < settings.process_fps < info.fps
            else 1
        )
        effective_fps = info.fps / stride
        gap_frames = max(1, round(info.fps * every_seconds_per_track))
        staff_zones_px = settings.staff_zones_in_pixels(info.width, info.height)

        confirmer = TrackConfirmer(settings.min_track_frames(effective_fps))
        if staff_classifier is not None:
            if (
                hasattr(staff_classifier, "set_staff_zones")
                and not getattr(staff_classifier, "staff_zones", None)
            ):
                staff_classifier.set_staff_zones(staff_zones_px)
            classifier: StaffClassifier = staff_classifier
        else:
            classifier = UniformStaffClassifier(
                white_threshold=settings.staff_white_threshold,
                staff_zones=staff_zones_px,
            )

        step_index = 0
        for frame_index, frame in reader.frames_with_index(stride=stride):
            confirmed = confirmer.filter(tracker.track(frame), step_index)
            customers, staff = classifier.classify(frame, confirmed, step_index)
            step_index += 1

            groups = (
                (("staff", staff, staff_dir),)
                if staff_only
                else (
                    ("staff", staff, staff_dir),
                    ("customer", customers, customer_dir),
                )
            )
            for role, group, target_dir in groups:
                for person in group:
                    tid = person.track_id
                    if saved_per_track.get(tid, 0) >= max_per_track:
                        continue
                    prev_frame = last_saved_frame.get(tid)
                    if prev_frame is not None and (frame_index - prev_frame) < gap_frames:
                        continue

                    crop = crop_person(
                        frame,
                        person.box,
                        padding=padding,
                        min_width=min_width,
                        min_height=min_height,
                    )
                    if crop is None:
                        continue

                    filename = f"{stem}_tid{tid:04d}_f{frame_index:06d}.jpg"
                    cv2.imwrite(str(target_dir / filename), crop)
                    saved_per_track[tid] = saved_per_track.get(tid, 0) + 1
                    last_saved_frame[tid] = frame_index
                    counts[role] += 1

    return counts


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    defaults = Settings.from_env()

    parser = argparse.ArgumentParser(
        description="Extract person crops pre-sorted into staff/ and customer/ folders"
    )
    parser.add_argument("--video", default=defaults.video_source, help="source video file")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "crops")
    parser.add_argument(
        "--every", type=float, default=1.5, help="min seconds between crops of the same track"
    )
    parser.add_argument(
        "--max-per-track", type=int, default=6, help="max crops saved per track ID"
    )
    parser.add_argument(
        "--staff-only",
        action="store_true",
        help="save only staff crops flat into --out (ideal for PPE labeling on Roboflow/LabelImg)",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=None,
        help="crop padding ratio (default: 0.10 for --staff-only, 0.05 otherwise)",
    )
    args = parser.parse_args()

    device = resolve_device(defaults.device)
    tracker = PersonTracker(
        model=load_yolo_model(defaults.model_path),
        confidence=defaults.confidence,
        image_size=defaults.image_size,
        device=device,
        tracker_config=defaults.tracker_config,
        iou=defaults.iou,
    )
    staff_classifier = None
    if args.staff_only and defaults.staff_classifier_path is not None:
        staff_classifier = ModelStaffClassifier(
            model=load_yolo_model(defaults.staff_classifier_path),
            device=device,
        )

    padding = args.padding if args.padding is not None else (0.10 if args.staff_only else 0.05)
    counts = extract_crops(
        video_source=args.video,
        output_dir=args.out,
        tracker=tracker,
        settings=defaults,
        every_seconds_per_track=args.every,
        max_per_track=args.max_per_track,
        min_width=48 if args.staff_only else 32,
        min_height=64 if args.staff_only else 48,
        staff_only=args.staff_only,
        padding=padding,
        staff_classifier=staff_classifier,
    )
    if args.staff_only:
        print(f"Saved {counts['staff']} staff-only crops (for PPE labeling) into {args.out}")
    else:
        print(
            f"Saved {counts['staff']} staff crops and {counts['customer']} customer crops into {args.out}"
        )


if __name__ == "__main__":
    main()
