"""Idempotent CSV -> PostgreSQL/SQLite loader.

Safely re-runnable: duplicate rows (same unique key) are skipped without error,
so the CV pipeline stays decoupled from DB availability and restarts never
double-insert data.

Usage:
    python -m src.backend.ingest --camera cam04 --occupancy data/output/tracked_video.occupancy.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.backend.db import (
    DwellVisitRecord,
    LineCrossingRecord,
    OccupancyRecord,
    ZoneEventRecord,
    create_db_engine,
    init_db,
    make_session_factory,
)


@dataclass(frozen=True)
class IngestStats:
    occupancy: int = 0
    events: int = 0
    dwell: int = 0
    crossings: int = 0


def _to_utc_dt(value: object) -> datetime:
    ts = pd.Timestamp(str(value))
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=timezone.utc)
    return ts.tz_convert("UTC").to_pydatetime()


def _insert_ignore_duplicates(session: Session, records: list[object]) -> int:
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


def ingest_occupancy_csv(session: Session, camera: str, csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    df = pd.read_csv(csv_path)
    if df.empty or "timestamp" not in df.columns:
        return 0
    records = [
        OccupancyRecord(
            camera=camera,
            timestamp=_to_utc_dt(row["timestamp"]),
            time_s=float(row.get("time_s", 0.0)),
            customers=int(row.get("customers", 0)),
            staff=int(row.get("staff", 0)),
            queue=int(row["queue"]) if ("queue" in df.columns and pd.notna(row["queue"])) else None,
            entries=(
                int(row["entries"])
                if ("entries" in df.columns and pd.notna(row["entries"]))
                else None
            ),
            exits=(
                int(row["exits"])
                if ("exits" in df.columns and pd.notna(row["exits"]))
                else None
            ),
        )
        for _, row in df.iterrows()
    ]
    return _insert_ignore_duplicates(session, records)


def ingest_events_csv(session: Session, camera: str, csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    df = pd.read_csv(csv_path)
    if df.empty or "timestamp" not in df.columns:
        return 0
    records = [
        ZoneEventRecord(
            camera=camera,
            timestamp=_to_utc_dt(row["timestamp"]),
            frame_index=int(row.get("frame_index", 0)),
            zone=str(row["zone"]),
            count=int(row["count"]),
            time_s=float(row.get("time_s", 0.0)),
        )
        for _, row in df.iterrows()
    ]
    return _insert_ignore_duplicates(session, records)


def ingest_dwell_csv(session: Session, camera: str, csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    df = pd.read_csv(csv_path)
    if df.empty or "entered_at" not in df.columns:
        return 0
    records = [
        DwellVisitRecord(
            camera=camera,
            zone=str(row["zone"]),
            track_id=int(row["track_id"]),
            entered_at=_to_utc_dt(row["entered_at"]),
            exited_at=_to_utc_dt(row["exited_at"]),
            enter_time_s=float(row.get("enter_time_s", 0.0)),
            exit_time_s=float(row.get("exit_time_s", 0.0)),
            duration_s=float(row.get("duration_s", 0.0)),
        )
        for _, row in df.iterrows()
    ]
    return _insert_ignore_duplicates(session, records)


def ingest_crossings_csv(session: Session, camera: str, csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    df = pd.read_csv(csv_path)
    if df.empty or "timestamp" not in df.columns:
        return 0
    records = [
        LineCrossingRecord(
            camera=camera,
            timestamp=_to_utc_dt(row["timestamp"]),
            frame_index=int(row.get("frame_index", 0)),
            track_id=int(row["track_id"]),
            direction=str(row["direction"]),
            time_s=float(row.get("time_s", 0.0)),
        )
        for _, row in df.iterrows()
    ]
    return _insert_ignore_duplicates(session, records)


def ingest_csv_bundle(
    session: Session,
    camera: str,
    occupancy_csv: Path,
    *,
    events_csv: Path | None = None,
    dwell_csv: Path | None = None,
    crossings_csv: Path | None = None,
) -> IngestStats:
    """Ingest an occupancy CSV and any sibling `.events.csv`, `.dwell.csv`, `.crossings.csv`."""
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

    return IngestStats(
        occupancy=ingest_occupancy_csv(session, camera, occupancy_csv),
        events=ingest_events_csv(session, camera, events_csv) if events_csv else 0,
        dwell=ingest_dwell_csv(session, camera, dwell_csv) if dwell_csv else 0,
        crossings=ingest_crossings_csv(session, camera, crossings_csv) if crossings_csv else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Load CCTV CSV outputs into PostgreSQL/SQLite")
    parser.add_argument("--camera", default="cam04", help="camera identifier (default: cam04)")
    parser.add_argument("--occupancy", type=Path, required=True, help="path to *.occupancy.csv")
    parser.add_argument("--events", type=Path, default=None)
    parser.add_argument("--dwell", type=Path, default=None)
    parser.add_argument("--crossings", type=Path, default=None)
    parser.add_argument("--database-url", default=None, help="override DATABASE_URL")
    args = parser.parse_args()

    engine = create_db_engine(args.database_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        stats = ingest_csv_bundle(
            session,
            args.camera,
            args.occupancy,
            events_csv=args.events,
            dwell_csv=args.dwell,
            crossings_csv=args.crossings,
        )
    print(
        f"Ingested ({args.camera}) -> occupancy={stats.occupancy} | "
        f"events={stats.events} | dwell={stats.dwell} | crossings={stats.crossings}"
    )


if __name__ == "__main__":
    main()
