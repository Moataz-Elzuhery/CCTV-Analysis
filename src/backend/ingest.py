"""Idempotent, incremental CSV -> PostgreSQL/SQLite loader.

Tracks each CSV file's byte offset + inode/size in a small JSON state file so
repeated runs (or `--watch` mode) parse ONLY newly appended lines instead of
re-reading the entire file every time.

Usage:
    # One-shot load:
    python -m src.backend.ingest --branch mansoura --camera cam04 --occupancy data/output/tracked_video.occupancy.csv

    # Continuous background sync for a single camera:
    python -m src.backend.ingest --branch mansoura --camera cam04 --occupancy data/output/cam04.occupancy.csv --watch --interval 5

    # Continuous sync for ALL cameras across ALL branches from a fleet manifest:
    python -m src.backend.ingest --fleet configs/fleet.json --watch --interval 5
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import signal
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.backend.db import (
    DwellVisitRecord,
    LineCrossingRecord,
    OccupancyRecord,
    OperationalIssueRecord,
    ZoneEventRecord,
    create_db_engine,
    init_db,
    make_session_factory,
)
from src.fleet import CameraSpec, load_fleet_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestStats:
    occupancy: int = 0
    events: int = 0
    dwell: int = 0
    crossings: int = 0
    issues: int = 0


def _to_utc_dt(value: object) -> datetime:
    ts = pd.Timestamp(str(value))
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=timezone.utc)
    return ts.tz_convert("UTC").to_pydatetime()


def _load_offsets(state_path: Path | None) -> dict[str, dict[str, int]]:
    if state_path is None or not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_offsets(state_path: Path | None, offsets: dict[str, dict[str, int]]) -> None:
    if state_path is None:
        return
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(offsets, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def _read_new_csv_rows(
    csv_path: Path,
    offsets: dict[str, dict[str, int]],
) -> tuple[list[dict[str, str]], int, int]:
    """Read only complete newly appended CSV rows since the last saved byte offset.

    Returns `(rows, new_offset, file_size)`. If the file was replaced or truncated,
    automatically resets to offset 0 and re-reads from the header.
    """
    if not csv_path.is_file():
        return [], 0, 0

    key = str(csv_path.resolve())
    file_size = csv_path.stat().st_size
    prev = offsets.get(key, {})
    prev_offset = int(prev.get("offset", 0))
    if prev_offset > file_size:
        prev_offset = 0  # file was truncated/overwritten -> start over

    if prev_offset == file_size and file_size > 0:
        return [], prev_offset, file_size

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        header_line = fh.readline()
        if not header_line:
            return [], 0, file_size
        header = next(csv.reader([header_line]), [])
        header_end = fh.tell()

        start_pos = max(prev_offset, header_end)
        fh.seek(start_pos)
        new_rows: list[dict[str, str]] = []
        last_complete_pos = start_pos

        while True:
            raw_line = fh.readline()
            if not raw_line:
                break
            # Ignore a partial trailing line being flushed concurrently
            if not raw_line.endswith("\n"):
                break
            last_complete_pos = fh.tell()
            values = next(csv.reader([raw_line]), [])
            if not values:
                continue
            row = {col: (values[i] if i < len(values) else "") for i, col in enumerate(header)}
            new_rows.append(row)

    return new_rows, last_complete_pos, file_size


def _insert_ignore_duplicates(session: Session, records: list[object]) -> int:
    if not records:
        return 0
    inserted = 0
    for rec in records:
        try:
            with session.begin_nested():
                session.add(rec)
                session.flush()
            inserted += 1
        except IntegrityError:
            continue
    session.commit()
    return inserted


def _opt_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def ingest_occupancy_csv(
    session: Session,
    camera: str,
    csv_path: Path,
    *,
    branch: str = "default",
    offsets: dict[str, dict[str, int]] | None = None,
) -> int:
    state = offsets if offsets is not None else {}
    rows, new_offset, file_size = _read_new_csv_rows(csv_path, state)
    if not rows:
        if csv_path.is_file():
            state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
        return 0
    records = [
        OccupancyRecord(
            branch=branch,
            camera=camera,
            timestamp=_to_utc_dt(r["timestamp"]),
            time_s=float(r.get("time_s") or 0.0),
            customers=int(float(r.get("customers") or 0)),
            staff=int(float(r.get("staff") or 0)),
            queue=_opt_int(r.get("queue")),
            entries=_opt_int(r.get("entries")),
            exits=_opt_int(r.get("exits")),
        )
        for r in rows
        if r.get("timestamp")
    ]
    inserted = _insert_ignore_duplicates(session, records)
    state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
    return inserted


def ingest_events_csv(
    session: Session,
    camera: str,
    csv_path: Path,
    *,
    branch: str = "default",
    offsets: dict[str, dict[str, int]] | None = None,
) -> int:
    state = offsets if offsets is not None else {}
    rows, new_offset, file_size = _read_new_csv_rows(csv_path, state)
    if not rows:
        if csv_path.is_file():
            state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
        return 0
    records = [
        ZoneEventRecord(
            branch=branch,
            camera=camera,
            timestamp=_to_utc_dt(r["timestamp"]),
            frame_index=int(float(r.get("frame_index") or 0)),
            zone=str(r["zone"]),
            count=int(float(r["count"])),
            time_s=float(r.get("time_s") or 0.0),
        )
        for r in rows
        if r.get("timestamp") and r.get("zone")
    ]
    inserted = _insert_ignore_duplicates(session, records)
    state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
    return inserted


def ingest_dwell_csv(
    session: Session,
    camera: str,
    csv_path: Path,
    *,
    branch: str = "default",
    offsets: dict[str, dict[str, int]] | None = None,
) -> int:
    state = offsets if offsets is not None else {}
    rows, new_offset, file_size = _read_new_csv_rows(csv_path, state)
    if not rows:
        if csv_path.is_file():
            state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
        return 0
    records = [
        DwellVisitRecord(
            branch=branch,
            camera=camera,
            zone=str(r["zone"]),
            track_id=int(float(r["track_id"])),
            entered_at=_to_utc_dt(r["entered_at"]),
            exited_at=_to_utc_dt(r["exited_at"]),
            enter_time_s=float(r.get("enter_time_s") or 0.0),
            exit_time_s=float(r.get("exit_time_s") or 0.0),
            duration_s=float(r.get("duration_s") or 0.0),
        )
        for r in rows
        if r.get("entered_at") and r.get("exited_at")
    ]
    inserted = _insert_ignore_duplicates(session, records)
    state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
    return inserted


def ingest_crossings_csv(
    session: Session,
    camera: str,
    csv_path: Path,
    *,
    branch: str = "default",
    offsets: dict[str, dict[str, int]] | None = None,
) -> int:
    state = offsets if offsets is not None else {}
    rows, new_offset, file_size = _read_new_csv_rows(csv_path, state)
    if not rows:
        if csv_path.is_file():
            state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
        return 0
    records = [
        LineCrossingRecord(
            branch=branch,
            camera=camera,
            timestamp=_to_utc_dt(r["timestamp"]),
            frame_index=int(float(r.get("frame_index") or 0)),
            track_id=int(float(r["track_id"])),
            direction=str(r["direction"]),
            time_s=float(r.get("time_s") or 0.0),
        )
        for r in rows
        if r.get("timestamp") and r.get("direction")
    ]
    inserted = _insert_ignore_duplicates(session, records)
    state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
    return inserted


def ingest_issues_csv(
    session: Session,
    camera: str,
    csv_path: Path,
    *,
    branch: str = "default",
    offsets: dict[str, dict[str, int]] | None = None,
) -> int:
    state = offsets if offsets is not None else {}
    rows, new_offset, file_size = _read_new_csv_rows(csv_path, state)
    if not rows:
        if csv_path.is_file():
            state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
        return 0
    records = [
        OperationalIssueRecord(
            branch=branch,
            camera=camera,
            issue_type=str(r["issue_type"]),
            department=str(r["department"]),
            severity=str(r["severity"]),
            started_at=_to_utc_dt(r["started_at"]),
            ended_at=_to_utc_dt(r["ended_at"]),
            duration_s=float(r.get("duration_s") or 0.0),
            details=str(r.get("details") or ""),
        )
        for r in rows
        if r.get("issue_type") and r.get("started_at")
    ]
    inserted = _insert_ignore_duplicates(session, records)
    state[str(csv_path.resolve())] = {"offset": new_offset, "size": file_size}
    return inserted


def ingest_csv_bundle(
    session: Session,
    camera: str,
    occupancy_csv: Path,
    *,
    branch: str = "default",
    events_csv: Path | None = None,
    dwell_csv: Path | None = None,
    crossings_csv: Path | None = None,
    issues_csv: Path | None = None,
    state_path: Path | None = None,
) -> IngestStats:
    """Ingest an occupancy CSV and sibling `.events.csv`, `.dwell.csv`, `.crossings.csv`, `.issues.csv`."""
    base_name = occupancy_csv.name
    if events_csv is None:
        candidate = occupancy_csv.with_name(base_name.replace(".occupancy.csv", ".events.csv"))
        events_csv = candidate if candidate != occupancy_csv else None
    if dwell_csv is None:
        candidate = occupancy_csv.with_name(base_name.replace(".occupancy.csv", ".dwell.csv"))
        dwell_csv = candidate if candidate != occupancy_csv else None
    if crossings_csv is None:
        candidate = occupancy_csv.with_name(base_name.replace(".occupancy.csv", ".crossings.csv"))
        crossings_csv = candidate if candidate != occupancy_csv else None
    if issues_csv is None:
        candidate = occupancy_csv.with_name(base_name.replace(".occupancy.csv", ".issues.csv"))
        issues_csv = candidate if candidate != occupancy_csv else None

    offsets = _load_offsets(state_path)
    stats = IngestStats(
        occupancy=ingest_occupancy_csv(session, camera, occupancy_csv, branch=branch, offsets=offsets),
        events=(
            ingest_events_csv(session, camera, events_csv, branch=branch, offsets=offsets)
            if events_csv
            else 0
        ),
        dwell=(
            ingest_dwell_csv(session, camera, dwell_csv, branch=branch, offsets=offsets)
            if dwell_csv
            else 0
        ),
        crossings=(
            ingest_crossings_csv(session, camera, crossings_csv, branch=branch, offsets=offsets)
            if crossings_csv
            else 0
        ),
        issues=(
            ingest_issues_csv(session, camera, issues_csv, branch=branch, offsets=offsets)
            if issues_csv
            else 0
        ),
    )
    _save_offsets(state_path, offsets)
    return stats


def ingest_fleet(
    session: Session,
    specs: list[CameraSpec],
    *,
    state_path: Path | None = None,
) -> dict[str, IngestStats]:
    """Ingest CSV bundles for every camera across all branches in `specs`."""
    results: dict[str, IngestStats] = {}
    for spec in specs:
        occupancy_csv = spec.occupancy_csv_path
        if not occupancy_csv.is_file():
            continue
        camera_state_path = (
            state_path
            if state_path is not None
            else occupancy_csv.with_name(f".{occupancy_csv.stem}.ingest_state.json")
        )
        results[spec.identifier] = ingest_csv_bundle(
            session,
            spec.name,
            occupancy_csv,
            branch=spec.branch,
            state_path=camera_state_path,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Load CCTV CSV outputs into PostgreSQL/SQLite")
    parser.add_argument("--branch", default="default", help="branch identifier (default: default)")
    parser.add_argument("--camera", default="cam04", help="camera identifier (default: cam04)")
    parser.add_argument(
        "--fleet", type=Path, default=None, help="fleet JSON manifest to ingest all branches/cameras"
    )
    parser.add_argument(
        "--branch-filter", default=None, help="optional branch filter when using --fleet"
    )
    parser.add_argument("--occupancy", type=Path, default=None, help="path to *.occupancy.csv")
    parser.add_argument("--events", type=Path, default=None)
    parser.add_argument("--dwell", type=Path, default=None)
    parser.add_argument("--crossings", type=Path, default=None)
    parser.add_argument("--issues", type=Path, default=None)
    parser.add_argument("--database-url", default=None, help="override DATABASE_URL")
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="JSON file tracking byte offsets (default: <occupancy>.ingest_state.json)",
    )
    parser.add_argument(
        "--watch", action="store_true", help="keep running and ingest newly appended rows continuously"
    )
    parser.add_argument(
        "--interval", type=float, default=5.0, help="poll interval in seconds for --watch (default: 5)"
    )
    args = parser.parse_args()

    if args.fleet is None and args.occupancy is None:
        parser.error("Provide either --fleet <manifest.json> or --occupancy <file.occupancy.csv>")

    state_path = args.state_file
    if args.fleet is None and state_path is None and args.occupancy is not None:
        state_path = args.occupancy.with_name(f".{args.occupancy.stem}.ingest_state.json")

    engine = create_db_engine(args.database_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)

    stop_event = threading.Event()
    if args.watch:
        def _stop(_sig, _frame):
            stop_event.set()
        signal.signal(signal.SIGINT, _stop)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _stop)

    while True:
        try:
            with SessionLocal() as session:
                if args.fleet is not None:
                    specs = load_fleet_config(args.fleet, branch_filter=args.branch_filter)
                    fleet_stats = ingest_fleet(session, specs, state_path=state_path)
                    total_new = sum(
                        s.occupancy + s.events + s.dwell + s.crossings + s.issues
                        for s in fleet_stats.values()
                    )
                    if total_new > 0 or not args.watch:
                        for cam_id, stats in fleet_stats.items():
                            print(
                                f"Ingested ({cam_id}) -> occupancy={stats.occupancy} | "
                                f"events={stats.events} | dwell={stats.dwell} | "
                                f"crossings={stats.crossings} | issues={stats.issues}",
                                flush=True,
                            )
                        if not fleet_stats:
                            print("No fleet occupancy CSV files found yet.", flush=True)
                else:
                    stats = ingest_csv_bundle(
                        session,
                        args.camera,
                        args.occupancy,
                        branch=args.branch,
                        events_csv=args.events,
                        dwell_csv=args.dwell,
                        crossings_csv=args.crossings,
                        issues_csv=args.issues,
                        state_path=state_path,
                    )
                    total_new = (
                        stats.occupancy + stats.events + stats.dwell + stats.crossings + stats.issues
                    )
                    if total_new > 0 or not args.watch:
                        print(
                            f"Ingested ({args.branch}/{args.camera}) -> occupancy={stats.occupancy} | "
                            f"events={stats.events} | dwell={stats.dwell} | "
                            f"crossings={stats.crossings} | issues={stats.issues}",
                            flush=True,
                        )
        except (OSError, SQLAlchemyError) as exc:
            if not args.watch:
                raise
            logger.warning("Transient ingest error (will retry in %.1fs): %s", args.interval, exc)
        if not args.watch or stop_event.wait(max(0.5, args.interval)):
            break


if __name__ == "__main__":
    main()
