"""Database models and session factory (PostgreSQL in production, SQLite for local dev).

Set `DATABASE_URL` in `.env`:
  * Production (external server): `postgresql://user:pass@localhost:5432/remas`
  * Local laptop testing (default): `sqlite:///data/output/remas.db`
"""

from __future__ import annotations

import logging
import os

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "output" / "remas.db"


def get_database_url(database_url: str | None = None) -> str:
    url = (database_url or os.environ.get("DATABASE_URL") or "").strip()
    if url:
        return url
    DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


class Base(DeclarativeBase):
    pass


class OccupancyRecord(Base):
    """Per-second zone occupancy snapshot; unique on `(branch, camera, timestamp)` for idempotent ingest."""

    __tablename__ = "occupancy_samples"
    __table_args__ = (
        UniqueConstraint("branch", "camera", "timestamp", name="uq_occupancy_branch_cam_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    branch: Mapped[str] = mapped_column(String(64), default="default", index=True)
    camera: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[object] = mapped_column(DateTime(timezone=True), index=True)
    time_s: Mapped[float] = mapped_column(Float, default=0.0)
    customers: Mapped[int] = mapped_column(Integer, default=0)
    staff: Mapped[int] = mapped_column(Integer, default=0)
    queue: Mapped[int | None] = mapped_column(Integer, nullable=True)
    entries: Mapped[int | None] = mapped_column(Integer, nullable=True)
    exits: Mapped[int | None] = mapped_column(Integer, nullable=True)


class ZoneEventRecord(Base):
    """Zone occupancy change event; unique per `(branch, camera, timestamp, zone, frame_index)` for idempotent ingest."""

    __tablename__ = "zone_events"
    __table_args__ = (
        UniqueConstraint(
            "branch", "camera", "timestamp", "zone", "frame_index", name="uq_event_branch_cam_ts_zone"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    branch: Mapped[str] = mapped_column(String(64), default="default", index=True)
    camera: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[object] = mapped_column(DateTime(timezone=True), index=True)
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    zone: Mapped[str] = mapped_column(String(64))
    count: Mapped[int] = mapped_column(Integer, default=0)
    time_s: Mapped[float] = mapped_column(Float, default=0.0)


class DwellVisitRecord(Base):
    """Completed customer visit duration in a zone; unique per `(branch, camera, zone, track_id, entered_at)` for idempotent ingest."""

    __tablename__ = "dwell_visits"
    __table_args__ = (
        UniqueConstraint("branch", "camera", "zone", "track_id", "entered_at", name="uq_dwell_visit"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    branch: Mapped[str] = mapped_column(String(64), default="default", index=True)
    camera: Mapped[str] = mapped_column(String(64), index=True)
    zone: Mapped[str] = mapped_column(String(64), index=True)
    track_id: Mapped[int] = mapped_column(Integer)
    entered_at: Mapped[object] = mapped_column(DateTime(timezone=True), index=True)
    exited_at: Mapped[object] = mapped_column(DateTime(timezone=True))
    enter_time_s: Mapped[float] = mapped_column(Float, default=0.0)
    exit_time_s: Mapped[float] = mapped_column(Float, default=0.0)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)


class LineCrossingRecord(Base):
    """Entry/exit line crossing event; unique per `(branch, camera, timestamp, track_id, direction)` for idempotent ingest."""

    __tablename__ = "line_crossings"
    __table_args__ = (
        UniqueConstraint(
            "branch",
            "camera",
            "timestamp",
            "track_id",
            "direction",
            name="uq_crossing_branch_cam_ts_tid_dir",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    branch: Mapped[str] = mapped_column(String(64), default="default", index=True)
    camera: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[object] = mapped_column(DateTime(timezone=True), index=True)
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    track_id: Mapped[int] = mapped_column(Integer)
    direction: Mapped[str] = mapped_column(String(16))
    time_s: Mapped[float] = mapped_column(Float, default=0.0)


class OperationalIssueRecord(Base):
    """Detected operational/service/PPE issue routed to a department; unique per `(branch, camera, issue_type, started_at, details)` for idempotent ingest."""

    __tablename__ = "operational_issues"
    __table_args__ = (
        UniqueConstraint(
            "branch",
            "camera",
            "issue_type",
            "started_at",
            "details",
            name="uq_issue_branch_cam_type_start_details",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    branch: Mapped[str] = mapped_column(String(64), default="default", index=True)
    camera: Mapped[str] = mapped_column(String(64), index=True)
    issue_type: Mapped[str] = mapped_column(String(48), index=True)
    department: Mapped[str] = mapped_column(String(48), index=True)
    severity: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[object] = mapped_column(DateTime(timezone=True), index=True)
    ended_at: Mapped[object] = mapped_column(DateTime(timezone=True))
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    details: Mapped[str] = mapped_column(String(256), default="")


class DashboardUser(Base):
    """Dashboard account scoped to a department (`all`, `operations`, `customer_service`, `food_safety`)."""

    __tablename__ = "dashboard_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    # "all" | "operations" | "customer_service" | "food_safety"
    department: Mapped[str] = mapped_column(String(48), default="all", index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


def create_db_engine(database_url: str | None = None):
    url = get_database_url(database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, connect_args=connect_args)


_ANALYTICS_TABLES = (
    "occupancy_samples",
    "zone_events",
    "dwell_visits",
    "line_crossings",
    "operational_issues",
)


def _ensure_branch_columns(engine) -> None:
    """Safely add `branch` column to pre-existing single-branch databases and warn on legacy constraints."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table_name in _ANALYTICS_TABLES:
            if table_name not in existing_tables:
                continue
            columns = {col["name"] for col in inspector.get_columns(table_name)}
            if "branch" not in columns:
                conn.execute(
                    text(
                        f"ALTER TABLE {table_name} "
                        "ADD COLUMN branch VARCHAR(64) NOT NULL DEFAULT 'default'"
                    )
                )
            for uq in inspector.get_unique_constraints(table_name):
                uq_cols = uq.get("column_names") or []
                if uq_cols and "branch" not in uq_cols:
                    logger.warning(
                        "Legacy unique constraint %r on '%s' (%s) does not include 'branch'. "
                        "Recreate or migrate the database before ingesting identical camera names across branches.",
                        uq.get("name"),
                        table_name,
                        uq_cols,
                    )


def init_db(engine) -> None:
    Base.metadata.create_all(engine)
    _ensure_branch_columns(engine)


def make_session_factory(engine) -> sessionmaker:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
