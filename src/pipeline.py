"""Glue: read frames -> track -> confirm -> classify -> count in zones -> stream CSV / draw.
Contains no model code, so it can be tested with a fake tracker."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from src.config import Settings
from src.conversion import NoPurchaseTracker
from src.counter import LineCounter
from src.csv_sinks import (
    StreamingDwellWriter,
    StreamingEventsWriter,
    StreamingIssuesWriter,
    StreamingLineEventsWriter,
    StreamingOccupancyWriter,
    now_iso,
)
from src.dwell import DwellTracker
from src.heatmap import HeatmapAccumulator
from src.operations import OperationsMonitor
from src.ppe_checker import PPEChecker
from src.schemas import (
    CountEvent,
    DwellRecord,
    OccupancySample,
    OperationalIssue,
    TrackedPerson,
    ZoneCountEvent,
)
from src.staff_classifier import StaffClassifier, UniformStaffClassifier
from src.track_filter import TrackConfirmer
from src.video_reader import VideoReader
from src.video_writer import VideoWriter
from src.visualizer import (
    BLUE,
    draw_entry_line,
    draw_people,
    draw_ppe_overlays,
    draw_zone_counters,
    draw_zones,
)
from src.zones import ZoneCounter

logger = logging.getLogger(__name__)

PROGRESS_LOG_EVERY = 100  # processed frames
MAX_CONSECUTIVE_FRAME_ERRORS = 10
QUIT_KEY = ord("q")


class Tracker(Protocol):
    def track(self, frame: np.ndarray) -> list[TrackedPerson]: ...


@dataclass
class RunSummary:
    frames_processed: int = 0
    fps: float = 0.0
    peak_counts: dict[str, int] = field(default_factory=dict)
    peak_staff: int = 0
    total_customers: int = 0
    entries: int = 0
    exits: int = 0
    dwell_visits: int = 0
    avg_dwell_s: float = 0.0
    max_dwell_s: float = 0.0
    issue_count: int = 0
    converted_visits: int = 0
    no_purchase_visits: int = 0
    conversion_rate_pct: float = 0.0
    ppe_compliance_pct: float | None = None
    unique_track_ids: dict[str, set[int]] = field(default_factory=dict)
    events: list[ZoneCountEvent] = field(default_factory=list)
    line_events: list[CountEvent] = field(default_factory=list)
    dwell_records: list[DwellRecord] = field(default_factory=list)
    issues: list[OperationalIssue] = field(default_factory=list)
    occupancy: list[OccupancySample] = field(default_factory=list)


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
    line_events_csv_path: Path | None = None,
    dwell_csv_path: Path | None = None,
    issues_csv_path: Path | None = None,
    heatmap_path: Path | None = None,
    heatmap_save_interval_s: float | None = None,
    ppe_checker: PPEChecker | None = None,
    stop_event: threading.Event | None = None,
    keep_history: bool = True,
    append_csv: bool = False,
    min_dwell_s: float = 5.0,
) -> RunSummary:
    summary = RunSummary()

    try:
        with VideoReader(
            settings.video_source,
            reconnect_delay_s=settings.reconnect_delay_s,
            max_reconnect_attempts=settings.max_reconnect_attempts,
            stall_timeout_s=settings.stall_timeout_s,
            stop_event=stop_event,
        ) as reader:
            info = reader.info
            summary.fps = info.fps
            stride = _frame_stride(info.fps, settings.process_fps)
            effective_fps = (
                min(info.fps, settings.process_fps)
                if (reader.is_stream and settings.process_fps > 0)
                else info.fps / stride
            )
            if not reader.is_stream and stride > 1:
                logger.info(
                    "Frame skipping enabled: 1 of every %d frames via grab() (%.1f -> %.1f FPS)",
                    stride, info.fps, effective_fps,
                )
            elif reader.is_stream:
                logger.info(
                    "Live stream latest-frame mode enabled (target %.1f FPS)",
                    effective_fps,
                )

            zones_px = settings.zones_in_pixels(info.width, info.height)
            staff_zones_px = settings.staff_zones_in_pixels(info.width, info.height)
            entry_line_px = settings.entry_line_in_pixels(info.width, info.height)
            line_counter = (
                LineCounter(entry_line_px[0], entry_line_px[1])
                if entry_line_px is not None
                else None
            )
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
                    staff_zone_confirm_frames=settings.staff_zone_confirm_frames,
                )
            counter = ZoneCounter(zones_px, track_unique_ids=keep_history)
            dwell_tracker = DwellTracker(min_dwell_s=min_dwell_s)
            cashier_zone_px = staff_zones_px.get("left_counter") or staff_zones_px.get("cashier")
            ops_monitor = OperationsMonitor(
                cashier_zone=cashier_zone_px,
                business_hours=settings.business_hours,
            )
            heatmap = (
                HeatmapAccumulator(info.width, info.height)
                if heatmap_path is not None
                else None
            )
            heatmap_bg: np.ndarray | None = None
            effective_heatmap_interval = (
                settings.heatmap_save_interval_s
                if heatmap_save_interval_s is None
                else max(0.0, heatmap_save_interval_s)
            )
            last_heatmap_save_s: float | None = None
            consecutive_frame_errors = 0
            conversion_tracker = (
                NoPurchaseTracker(min_visit_s=min_dwell_s)
                if "queue" in zones_px
                else None
            )

            min_interval_s = (
                (1.0 / settings.process_fps)
                if (reader.is_stream and settings.process_fps > 0)
                else 0.0
            )
            stream_start_mono = time.monotonic()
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
                    stack.enter_context(
                        StreamingEventsWriter(events_csv_path, info.fps, append=append_csv)
                    )
                    if events_csv_path is not None
                    else None
                )
                occupancy_sink = (
                    stack.enter_context(
                        StreamingOccupancyWriter(
                            occupancy_csv_path,
                            zones_px.keys(),
                            include_line_counts=line_counter is not None,
                            append=append_csv,
                        )
                    )
                    if occupancy_csv_path is not None
                    else None
                )
                line_events_sink = (
                    stack.enter_context(
                        StreamingLineEventsWriter(
                            line_events_csv_path, info.fps, append=append_csv
                        )
                    )
                    if (line_events_csv_path is not None and line_counter is not None)
                    else None
                )
                dwell_sink = (
                    stack.enter_context(StreamingDwellWriter(dwell_csv_path, append=append_csv))
                    if dwell_csv_path is not None
                    else None
                )
                issues_sink = (
                    stack.enter_context(StreamingIssuesWriter(issues_csv_path, append=append_csv))
                    if issues_csv_path is not None
                    else None
                )

                try:
                    for frame_index, frame in reader.frames_with_index(stride=stride):
                        if stop_event is not None and stop_event.is_set():
                            logger.info("Stop signal received; exiting cleanly")
                            break

                        if frame is None or getattr(frame, "size", 0) == 0:
                            logger.warning("Skipping empty/corrupted frame at index %d", frame_index)
                            continue

                        iter_start_mono = time.monotonic()
                        ts = now_iso()
                        time_s = (
                            round(iter_start_mono - stream_start_mono, 2)
                            if reader.is_stream
                            else round(frame_index / info.fps, 2)
                        )

                        try:
                            step_index = summary.frames_processed
                            if heatmap is not None and heatmap_bg is None:
                                heatmap_bg = frame.copy()
                            # 1. Track & confirm
                            confirmed = confirmer.filter(tracker.track(frame), step_index)
                            # 2. Classify staff vs customers
                            customers, staff = _split_roles(frame, confirmed, classifier, step_index)
                            # 3. Update zones, dwell, operations, PPE, heatmap
                            update = counter.update(customers, frame_index)

                            if heatmap is not None:
                                heatmap.update(update.people_by_zone.get("customers", []))
                                if heatmap_path is not None and effective_heatmap_interval > 0:
                                    if last_heatmap_save_s is None:
                                        last_heatmap_save_s = time_s
                                    elif (time_s - last_heatmap_save_s) >= effective_heatmap_interval:
                                        try:
                                            heatmap.save(heatmap_path, background=heatmap_bg)
                                        except OSError as exc:
                                            logger.warning("Failed to save periodic heatmap: %s", exc)
                                        last_heatmap_save_s = time_s
                            if conversion_tracker is not None:
                                conversion_tracker.update(
                                    customers_in_store=update.people_by_zone.get("customers", []),
                                    customers_at_checkout=update.people_by_zone.get("queue", []),
                                    time_s=time_s,
                                )

                            completed_dwell = dwell_tracker.update(update.people_by_zone, time_s, ts)
                            if completed_dwell:
                                if dwell_sink is not None:
                                    dwell_sink.write(completed_dwell)
                                if keep_history:
                                    summary.dwell_records.extend(completed_dwell)

                            new_issues = ops_monitor.update(
                                staff=staff,
                                queue_count=counter.current_counts.get("queue", 0),
                                time_s=time_s,
                                timestamp=ts,
                            )
                            if new_issues:
                                if issues_sink is not None:
                                    issues_sink.write(new_issues)
                                if keep_history:
                                    summary.issues.extend(new_issues)

                            if ppe_checker is not None:
                                ppe_issues = ppe_checker.check(
                                    frame, staff, time_s=time_s, timestamp=ts
                                )
                                if ppe_issues:
                                    if issues_sink is not None:
                                        issues_sink.write(ppe_issues)
                                    if keep_history:
                                        summary.issues.extend(ppe_issues)

                            if update.events:
                                stamped_events = [replace(e, timestamp=ts) for e in update.events]
                                if events_sink is not None:
                                    events_sink.write(stamped_events, time_s=time_s)
                                if keep_history:
                                    summary.events.extend(stamped_events)

                            if line_counter is not None:
                                crossings = line_counter.update(customers, step_index)
                                if crossings:
                                    stamped_crossings = [replace(c, timestamp=ts) for c in crossings]
                                    if line_events_sink is not None:
                                        line_events_sink.write(stamped_crossings, time_s=time_s)
                                    if keep_history:
                                        summary.line_events.extend(stamped_crossings)

                            if len(staff) > summary.peak_staff:
                                summary.peak_staff = len(staff)

                            # 4. Stream per-second snapshot & draw overlays
                            current_sec = int(time_s)
                            if current_sec > last_sampled_sec:
                                last_sampled_sec = current_sec
                                snapshot = {**counter.current_counts, "staff": len(staff)}
                                if line_counter is not None:
                                    snapshot["entries"] = line_counter.entries
                                    snapshot["exits"] = line_counter.exits
                                if occupancy_sink is not None:
                                    occupancy_sink.write(time_s, snapshot, timestamp=ts)
                                if keep_history:
                                    summary.occupancy.append(OccupancySample(ts, time_s, snapshot))

                            if writer is not None or show:
                                in_zone_ids = {
                                    p.track_id
                                    for group in update.people_by_zone.values()
                                    for p in group
                                }
                                staff_ids = {p.track_id for p in staff}
                                draw_zones(frame, zones_px)
                                draw_zones(frame, staff_zones_px, color=BLUE)
                                if entry_line_px is not None:
                                    draw_entry_line(frame, entry_line_px[0], entry_line_px[1])
                                draw_people(
                                    frame, confirmed, in_zone_ids=in_zone_ids, staff_ids=staff_ids
                                )
                                if ppe_checker is not None:
                                    draw_ppe_overlays(frame, staff, ppe_checker.last_statuses)
                                draw_zone_counters(
                                    frame,
                                    counter.current_counts,
                                    counter.peak_counts,
                                    staff_count=len(staff),
                                    total_customers=None,
                                    entries=line_counter.entries if line_counter is not None else None,
                                    exits=line_counter.exits if line_counter is not None else None,
                                )
                                if writer is not None:
                                    writer.write(frame)

                            consecutive_frame_errors = 0
                            summary.frames_processed += 1
                        except cv2.error as exc:
                            consecutive_frame_errors += 1
                            logger.warning(
                                "OpenCV error processing frame %d (%d/%d): %s",
                                frame_index,
                                consecutive_frame_errors,
                                MAX_CONSECUTIVE_FRAME_ERRORS,
                                exc,
                            )
                            if consecutive_frame_errors >= MAX_CONSECUTIVE_FRAME_ERRORS:
                                raise
                            continue
                        _log_progress(summary.frames_processed, info.total_frames // stride)

                        if show and _user_pressed_quit(frame):
                            logger.info("Stopped by user")
                            break

                        if min_interval_s > 0.0:
                            remaining = min_interval_s - (time.monotonic() - iter_start_mono)
                            if remaining > 0.0:
                                if stop_event is not None:
                                    if stop_event.wait(remaining):
                                        logger.info("Stop signal received; exiting cleanly")
                                        break
                                else:
                                    time.sleep(remaining)
                except KeyboardInterrupt:
                    logger.info("Interrupted by user (Ctrl+C); exiting cleanly")
                finally:
                    flushed_dwell = dwell_tracker.flush()
                    if flushed_dwell:
                        if dwell_sink is not None:
                            dwell_sink.write(flushed_dwell)
                        if keep_history:
                            summary.dwell_records.extend(flushed_dwell)
                    flushed_issues = ops_monitor.flush()
                    if ppe_checker is not None:
                        flushed_issues.extend(ppe_checker.flush())
                    if flushed_issues:
                        if issues_sink is not None:
                            issues_sink.write(flushed_issues)
                        if keep_history:
                            summary.issues.extend(flushed_issues)
                    if conversion_tracker is not None:
                        conversion_tracker.flush()
                    if heatmap is not None and heatmap_path is not None:
                        heatmap.save(heatmap_path, background=heatmap_bg)

        summary.peak_counts = dict(counter.peak_counts)
        summary.total_customers = dwell_tracker.zone_total("customers")
        summary.dwell_visits = dwell_tracker.completed_visits
        summary.avg_dwell_s = dwell_tracker.avg_dwell_s
        summary.max_dwell_s = dwell_tracker.max_dwell_s
        summary.issue_count = (
            ops_monitor.cashier_absence_count
            + ops_monitor.queue_congestion_count
            + (ppe_checker.violation_count if ppe_checker is not None else 0)
        )
        if ppe_checker is not None and ppe_checker.total_checks > 0:
            summary.ppe_compliance_pct = ppe_checker.compliance_rate_pct
        if conversion_tracker is not None:
            summary.converted_visits = conversion_tracker.converted_visits
            summary.no_purchase_visits = conversion_tracker.no_purchase_visits
            summary.conversion_rate_pct = conversion_tracker.conversion_rate_pct
        if line_counter is not None:
            summary.entries = line_counter.entries
            summary.exits = line_counter.exits
        if keep_history:
            summary.unique_track_ids = {
                name: set(ids) for name, ids in counter.unique_track_ids.items()
            }
    finally:
        if show:
            cv2.destroyAllWindows()

    return summary


def save_events_csv(summary: RunSummary, csv_path: Path) -> None:
    """Save every zone-occupancy change: timestamp, frame_index, zone, count, time_s."""
    events = pd.DataFrame(
        [(e.timestamp, e.frame_index, e.zone, e.count) for e in summary.events],
        columns=["timestamp", "frame_index", "zone", "count"],
    )
    if summary.fps > 0:
        events["time_s"] = (events["frame_index"] / summary.fps).round(2)
    else:
        events["time_s"] = 0.0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(csv_path, index=False)


def save_occupancy_csv(summary: RunSummary, csv_path: Path) -> None:
    """Save per-second zone occupancy: timestamp, time_s, <zone1>, ..., staff[, entries, exits]."""
    rows = [
        {"timestamp": s.timestamp, "time_s": s.time_s, **s.counts}
        for s in summary.occupancy
    ]
    columns = ["timestamp", "time_s", *summary.peak_counts.keys(), "staff"]
    if rows and "entries" in rows[0]:
        columns.extend(["entries", "exits"])
    df = pd.DataFrame(rows, columns=columns if rows else ["timestamp", "time_s"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def save_dwell_csv(summary: RunSummary, csv_path: Path) -> None:
    """Save completed per-customer dwell/waiting records."""
    rows = [
        {
            "zone": r.zone,
            "track_id": r.track_id,
            "entered_at": r.entered_at,
            "exited_at": r.exited_at,
            "enter_time_s": r.enter_time_s,
            "exit_time_s": r.exit_time_s,
            "duration_s": r.duration_s,
        }
        for r in summary.dwell_records
    ]
    df = pd.DataFrame(rows, columns=StreamingDwellWriter.HEADER)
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
