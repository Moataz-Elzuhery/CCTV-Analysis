"""Glue: read frames -> track -> confirm -> classify -> count in zones -> stream CSV / draw.
Contains no model code, so it can be tested with a fake tracker."""

from __future__ import annotations

import logging
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from src.config import Settings
from src.csv_sinks import StreamingEventsWriter, StreamingOccupancyWriter
from src.schemas import TrackedPerson, ZoneCountEvent
from src.staff_classifier import StaffClassifier, UniformStaffClassifier
from src.track_filter import TrackConfirmer
from src.video_reader import VideoReader
from src.video_writer import VideoWriter
from src.visualizer import BLUE, draw_people, draw_zone_counters, draw_zones
from src.zones import ZoneCounter

logger = logging.getLogger(__name__)

PROGRESS_LOG_EVERY = 100  # processed frames
QUIT_KEY = ord("q")


class Tracker(Protocol):
    def track(self, frame: np.ndarray) -> list[TrackedPerson]: ...


@dataclass
class RunSummary:
    frames_processed: int = 0
    fps: float = 0.0
    peak_counts: dict[str, int] = field(default_factory=dict)
    peak_staff: int = 0
    unique_track_ids: dict[str, set[int]] = field(default_factory=dict)
    events: list[ZoneCountEvent] = field(default_factory=list)
    occupancy: list[tuple[float, dict[str, int]]] = field(default_factory=list)


def _frame_stride(source_fps: float, target_fps: float) -> int:
    if target_fps <= 0 or target_fps >= source_fps:
        return 1
    return max(1, round(source_fps / target_fps))


def run_pipeline(
    settings: Settings,
    tracker: Tracker,
    show: bool = False,
    staff_classifier: StaffClassifier | None = None,
    *,
    events_csv_path: Path | None = None,
    occupancy_csv_path: Path | None = None,
    stop_event: threading.Event | None = None,
    keep_history: bool = True,
) -> RunSummary:
    summary = RunSummary()

    try:
        with VideoReader(
            settings.video_source,
            reconnect_delay_s=settings.reconnect_delay_s,
            max_reconnect_attempts=settings.max_reconnect_attempts,
            stop_event=stop_event,
        ) as reader:
            info = reader.info
            summary.fps = info.fps
            stride = _frame_stride(info.fps, settings.process_fps)
            effective_fps = info.fps / stride
            if stride > 1:
                logger.info(
                    "Frame skipping enabled: 1 of every %d frames (%.1f -> %.1f FPS)",
                    stride, info.fps, effective_fps,
                )

            zones_px = settings.zones_in_pixels(info.width, info.height)
            staff_zones_px = settings.staff_zones_in_pixels(info.width, info.height)
            confirmer = TrackConfirmer(settings.min_track_frames(effective_fps))
            classifier: StaffClassifier = (
                staff_classifier
                if staff_classifier is not None
                else UniformStaffClassifier(
                    white_threshold=settings.staff_white_threshold,
                    staff_zones=staff_zones_px,
                )
            )
            counter = ZoneCounter(zones_px, track_unique_ids=keep_history)

            last_sampled_sec = -1
            with ExitStack() as stack:
                writer = (
                    stack.enter_context(
                        VideoWriter(settings.output_path, replace(info, fps=effective_fps))
                    )
                    if settings.save_video
                    else None
                )
                events_sink = (
                    stack.enter_context(StreamingEventsWriter(events_csv_path, info.fps))
                    if events_csv_path is not None
                    else None
                )
                occupancy_sink = (
                    stack.enter_context(
                        StreamingOccupancyWriter(occupancy_csv_path, zones_px.keys())
                    )
                    if occupancy_csv_path is not None
                    else None
                )

                try:
                    for frame_index, frame in enumerate(reader.frames()):
                        if stop_event is not None and stop_event.is_set():
                            logger.info("Stop signal received; exiting cleanly")
                            break
                        if frame_index % stride != 0:
                            continue

                        step_index = summary.frames_processed
                        confirmed = confirmer.filter(tracker.track(frame), step_index)
                        customers, staff = _split_roles(frame, confirmed, classifier, step_index)
                        update = counter.update(customers, frame_index)

                        if update.events:
                            if events_sink is not None:
                                events_sink.write(update.events)
                            if keep_history:
                                summary.events.extend(update.events)

                        if len(staff) > summary.peak_staff:
                            summary.peak_staff = len(staff)

                        current_sec = int(frame_index / info.fps)
                        if current_sec > last_sampled_sec:
                            last_sampled_sec = current_sec
                            time_s = round(frame_index / info.fps, 2)
                            snapshot = {**counter.current_counts, "staff": len(staff)}
                            if occupancy_sink is not None:
                                occupancy_sink.write(time_s, snapshot)
                            if keep_history:
                                summary.occupancy.append((time_s, snapshot))

                        if writer is not None or show:
                            in_zone_ids = {
                                p.track_id
                                for group in update.people_by_zone.values()
                                for p in group
                            }
                            staff_ids = {p.track_id for p in staff}
                            draw_zones(frame, zones_px)
                            draw_zones(frame, staff_zones_px, color=BLUE)
                            draw_people(
                                frame, confirmed, in_zone_ids=in_zone_ids, staff_ids=staff_ids
                            )
                            draw_zone_counters(
                                frame,
                                counter.current_counts,
                                counter.peak_counts,
                                staff_count=len(staff),
                            )
                            if writer is not None:
                                writer.write(frame)

                        summary.frames_processed += 1
                        _log_progress(summary.frames_processed, info.total_frames // stride)

                        if show and _user_pressed_quit(frame):
                            logger.info("Stopped by user")
                            break
                except KeyboardInterrupt:
                    logger.info("Interrupted by user (Ctrl+C); exiting cleanly")

        summary.peak_counts = dict(counter.peak_counts)
        if keep_history:
            summary.unique_track_ids = {
                name: set(ids) for name, ids in counter.unique_track_ids.items()
            }
    finally:
        if show:
            cv2.destroyAllWindows()

    return summary


def save_events_csv(summary: RunSummary, csv_path: Path) -> None:
    """Save every zone-occupancy change: frame_index, zone, count, time_s."""
    events = pd.DataFrame(
        [(e.frame_index, e.zone, e.count) for e in summary.events],
        columns=["frame_index", "zone", "count"],
    )
    if summary.fps > 0:
        events["time_s"] = (events["frame_index"] / summary.fps).round(2)
    else:
        events["time_s"] = 0.0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(csv_path, index=False)


def save_occupancy_csv(summary: RunSummary, csv_path: Path) -> None:
    """Save per-second zone occupancy: time_s, <zone1>, ..., staff."""
    rows = [{"time_s": time_s, **counts} for time_s, counts in summary.occupancy]
    columns = ["time_s", *summary.peak_counts.keys(), "staff"]
    df = pd.DataFrame(rows, columns=columns if rows else ["time_s"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def _split_roles(
    frame: np.ndarray,
    people: list[TrackedPerson],
    classifier: StaffClassifier,
    step_index: int,
) -> tuple[list[TrackedPerson], list[TrackedPerson]]:
    """Use model-predicted roles when available; otherwise fall back to heuristic."""
    customers = [p for p in people if p.role == "customer"]
    staff = [p for p in people if p.role == "staff"]
    unknown = [p for p in people if p.role not in ("customer", "staff")]
    if unknown:
        h_customers, h_staff = classifier.classify(frame, unknown, step_index)
        customers.extend(h_customers)
        staff.extend(h_staff)
    return customers, staff


def _user_pressed_quit(frame: np.ndarray) -> bool:
    cv2.imshow("Remas CCTV (press q to quit)", frame)
    return cv2.waitKey(1) & 0xFF == QUIT_KEY


def _log_progress(done: int, total: int) -> None:
    if done % PROGRESS_LOG_EVERY == 0:
        suffix = f"/{total}" if total > 0 else ""
        logger.info("Processed %d%s frames", done, suffix)
