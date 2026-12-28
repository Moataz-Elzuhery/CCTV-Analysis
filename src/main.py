"""Command-line entry point.  Run from the project root:

    python -m src.main
    python -m src.main --video data/raw/cam1.mp4 --device cpu --show
    python -m src.main --video rtsp://user:pass@192.168.1.10:554/stream1 --headless
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from src.config import PROJECT_ROOT, Settings, resolve_device
from src.detector import load_yolo_model
from src.logging_setup import setup_logging
from src.pipeline import run_pipeline
from src.ppe_checker import PPEChecker
from src.staff_classifier import ModelStaffClassifier
from src.tracker import PersonTracker

logger = logging.getLogger("remas")


def parse_args(defaults: Settings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remas CCTV people tracking & counting")
    parser.add_argument(
        "--branch", default=None,
        help="branch identifier for multi-branch analytics (overrides config/env when passed)",
    )
    parser.add_argument(
        "--camera", default=None,
        help="camera identifier within the branch (overrides config/env when passed)",
    )
    parser.add_argument(
        "--camera-config", type=Path, default=defaults.camera_config,
        help="optional per-camera JSON config (e.g. configs/cameras/cam04.json)",
    )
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
    parser.add_argument(
        "--headless", action="store_true",
        help="24/7 server mode: no GUI windows, no MP4 output, bounded RAM, streaming CSVs",
    )
    parser.add_argument(
        "--append", action="store_true",
        help="append to existing CSV files instead of overwriting (always enabled for live streams)",
    )
    return parser.parse_args()


def _install_signal_handlers(stop_event: threading.Event) -> None:
    def _handle(signum, _frame):
        logger.info("Received signal %d; requesting graceful shutdown...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle)


def _resolve_output_stem(
    output_path: Path,
    *,
    is_stream: bool,
    camera_config: Path | None,
    explicit_output: bool,
) -> Path:
    """Keep live-stream CSV history separate from default local test outputs."""
    if explicit_output or not is_stream:
        return output_path
    stem = camera_config.stem if camera_config is not None else "live"
    return output_path.parent / f"{stem}{output_path.suffix or '.mp4'}"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")  # real environment variables still win
    defaults = Settings.from_env()
    args = parse_args(defaults)

    headless = args.headless
    show = False if headless else args.show
    save_video = False if (headless or args.no_video) else True
    is_stream = "://" in args.video

    output_path = _resolve_output_stem(
        args.output,
        is_stream=is_stream,
        camera_config=args.camera_config,
        explicit_output=args.output != defaults.output_path,
    )

    settings = replace(
        defaults,
        video_source=args.video,
        output_path=output_path,
        model_path=args.model,
        confidence=args.conf,
        device=resolve_device(args.device),
        process_fps=args.process_fps,
        save_video=save_video,
    )
    if args.camera_config is not None and args.camera_config != defaults.camera_config:
        settings = settings.with_camera_config(args.camera_config)

    # Explicit CLI identity flags always override defaults, env, and camera JSON metadata.
    identity_updates: dict[str, str] = {}
    if args.branch is not None:
        identity_updates["branch_name"] = args.branch
    if args.camera is not None:
        identity_updates["camera_name"] = args.camera
    if identity_updates:
        settings = replace(settings, **identity_updates)

    log_file = setup_logging(settings.log_dir)
    logger.info(
        "Starting | branch=%s | camera=%s | device=%s | headless=%s | log=%s",
        settings.branch_name, settings.camera_name, settings.device, headless, log_file,
    )

    stop_event = threading.Event()
    _install_signal_handlers(stop_event)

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
            threshold=settings.staff_cls_threshold,
            staff_zone_confirm_frames=settings.staff_zone_confirm_frames,
        )
    ppe_checker = None
    if settings.ppe_model_path is not None:
        logger.info("Using PPE compliance model: %s", settings.ppe_model_path)
        ppe_checker = PPEChecker(
            model=load_yolo_model(settings.ppe_model_path),
            device=settings.device,
            confidence=settings.ppe_confidence,
            violation_after_s=settings.ppe_violation_after_s,
            seen_grace_s=settings.ppe_seen_grace_s,
        )

    csv_path = settings.output_path.with_suffix(".events.csv")
    occupancy_path = settings.output_path.with_suffix(".occupancy.csv")
    dwell_path = settings.output_path.with_suffix(".dwell.csv")
    issues_path = settings.output_path.with_suffix(".issues.csv")
    heatmap_path = settings.output_path.with_suffix(".heatmap.png")
    crossings_path = (
        settings.output_path.with_suffix(".crossings.csv")
        if settings.entry_line is not None
        else None
    )

    summary = run_pipeline(
        settings,
        tracker,
        show=show,
        staff_classifier=staff_classifier,
        events_csv_path=csv_path,
        occupancy_csv_path=occupancy_path,
        line_events_csv_path=crossings_path,
        dwell_csv_path=dwell_path,
        issues_csv_path=issues_path,
        heatmap_path=heatmap_path,
        ppe_checker=ppe_checker,
        stop_event=stop_event,
        keep_history=not (headless or is_stream),
        append_csv=args.append or is_stream,
    )

    zone_stats = " | ".join(
        f"{name}: peak={peak}"
        for name, peak in summary.peak_counts.items()
    )
    line_stats = (
        f" | in={summary.entries} | out={summary.exits}"
        if settings.entry_line is not None
        else ""
    )
    dwell_stats = (
        f" | dwell_avg={summary.avg_dwell_s:.1f}s (max={summary.max_dwell_s:.1f}s, n={summary.dwell_visits})"
        if summary.dwell_visits > 0
        else ""
    )
    issue_stats = f" | issues={summary.issue_count}" if summary.issue_count > 0 else ""
    conv_stats = (
        f" | converted={summary.converted_visits} | no_purchase={summary.no_purchase_visits}"
        f" ({summary.conversion_rate_pct:.1f}%)"
        if (summary.converted_visits + summary.no_purchase_visits) > 0
        else ""
    )
    ppe_stats = (
        f" | ppe_compliance={summary.ppe_compliance_pct:.1f}%"
        if summary.ppe_compliance_pct is not None
        else ""
    )
    logger.info(
        "Done: %d frames | %s | staff_peak=%d%s%s%s%s%s",
        summary.frames_processed,
        zone_stats,
        summary.peak_staff,
        line_stats,
        dwell_stats,
        issue_stats,
        conv_stats,
        ppe_stats,
    )
    video_info = str(settings.output_path) if settings.save_video else "(skipped)"
    crossings_info = f" | Crossings: {crossings_path}" if crossings_path is not None else ""
    logger.info(
        "Video: %s | Events: %s | Occupancy: %s | Dwell: %s | Issues: %s | Heatmap: %s%s",
        video_info, csv_path, occupancy_path, dwell_path, issues_path, heatmap_path, crossings_info,
    )


if __name__ == "__main__":
    main()
