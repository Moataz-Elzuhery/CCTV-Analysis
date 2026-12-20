"""Command-line entry point.  Run from the project root:

    python -m src.main
    python -m src.main --video data/raw/cam1.mp4 --device cpu --show
    python -m src.main --video rtsp://user:pass@192.168.1.10:554/stream1
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from src.config import PROJECT_ROOT, Settings, resolve_device
from src.detector import load_yolo_model
from src.pipeline import run_pipeline, save_events_csv, save_occupancy_csv
from src.staff_classifier import ModelStaffClassifier
from src.tracker import PersonTracker

logger = logging.getLogger("remas")


def parse_args(defaults: Settings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remas CCTV people tracking & counting")
    parser.add_argument("--video", default=defaults.video_source, help="video file or RTSP URL")
    parser.add_argument("--output", type=Path, default=defaults.output_path)
    parser.add_argument("--model", type=Path, default=defaults.model_path)
    parser.add_argument("--conf", type=float, default=defaults.confidence)
    parser.add_argument("--device", default=defaults.device, help="auto | cpu | 0")
    parser.add_argument(
        "--process-fps", type=float, default=defaults.process_fps,
        help="target analysis FPS (0 = every frame; e.g. 6 for faster 24/7 CCTV)",
    )
    parser.add_argument("--no-video", action="store_true", help="skip writing annotated MP4")
    parser.add_argument("--show", action="store_true", help="display a live preview window")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    load_dotenv(PROJECT_ROOT / ".env")  # real environment variables still win
    defaults = Settings.from_env()
    args = parse_args(defaults)
    settings = replace(
        defaults,
        video_source=args.video,
        output_path=args.output,
        model_path=args.model,
        confidence=args.conf,
        device=resolve_device(args.device),
        process_fps=args.process_fps,
        save_video=not args.no_video,
    )
    logger.info("Running on device: %s", settings.device)

    tracker = PersonTracker(
        model=load_yolo_model(settings.model_path),
        confidence=settings.confidence,
        image_size=settings.image_size,
        device=settings.device,
        tracker_config=settings.tracker_config,
        iou=settings.iou,
    )
    staff_classifier = None
    if settings.staff_classifier_path is not None:
        logger.info("Using trained staff classifier: %s", settings.staff_classifier_path)
        staff_classifier = ModelStaffClassifier(
            model=load_yolo_model(settings.staff_classifier_path),
            device=settings.device,
        )

    summary = run_pipeline(settings, tracker, show=args.show, staff_classifier=staff_classifier)

    csv_path = settings.output_path.with_suffix(".events.csv")
    save_events_csv(summary, csv_path)
    occupancy_path = settings.output_path.with_suffix(".occupancy.csv")
    save_occupancy_csv(summary, occupancy_path)

    zone_stats = " | ".join(
        f"{name}: peak={peak}, confirmed_ids={len(summary.unique_track_ids.get(name, set()))}"
        for name, peak in summary.peak_counts.items()
    )
    logger.info(
        "Done: %d frames | %s | staff_peak=%d",
        summary.frames_processed, zone_stats, summary.peak_staff,
    )
    video_info = str(settings.output_path) if settings.save_video else "(skipped)"
    logger.info("Video: %s | Events: %s | Occupancy: %s", video_info, csv_path, occupancy_path)


if __name__ == "__main__":
    main()
