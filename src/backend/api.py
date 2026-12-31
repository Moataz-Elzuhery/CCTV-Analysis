"""FastAPI backend + built-in Arabic RTL analytics dashboard (Phase 6).

Run locally (SQLite by default, or set DATABASE_URL for PostgreSQL):
    uvicorn src.backend.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from sqlalchemy import and_, desc, func, select
from sqlalchemy.orm import Session

from src.backend.auth import verify_password
from src.config import PROJECT_ROOT
from src.backend.db import (
    DashboardUser,
    DwellVisitRecord,
    LineCrossingRecord,
    OccupancyRecord,
    OperationalIssueRecord,
    create_db_engine,
    init_db,
    make_session_factory,
)
from tools.report import DEFAULT_TZ, build_report

logger = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"
DASHBOARD_INDEX_PATH = DASHBOARD_DIR / "index.html"
DASHBOARD_STATIC_DIR = DASHBOARD_DIR / "static"


def _validate_tz(tz_name: str) -> ZoneInfo:
    """Validate an IANA timezone name or return HTTP 400."""
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid timezone: {tz_name!r}",
        ) from exc


def _to_local_iso(dt: datetime, tz_name: str = DEFAULT_TZ) -> str:
    """Convert a DB datetime (which SQLite returns naive-UTC) into local ISO-8601."""
    utc_dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return utc_dt.astimezone(ZoneInfo(tz_name)).isoformat()


def _load_frames(
    session: Session,
    camera: str | None = None,
    *,
    branch: str | None = None,
    days: int | None = 7,
    tz: str = DEFAULT_TZ,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    occ_stmt = select(OccupancyRecord).order_by(OccupancyRecord.timestamp)
    dwell_stmt = select(DwellVisitRecord).order_by(DwellVisitRecord.entered_at)
    cross_stmt = select(LineCrossingRecord).order_by(LineCrossingRecord.timestamp)
    if branch:
        occ_stmt = occ_stmt.where(OccupancyRecord.branch == branch)
        dwell_stmt = dwell_stmt.where(DwellVisitRecord.branch == branch)
        cross_stmt = cross_stmt.where(LineCrossingRecord.branch == branch)
    if camera:
        occ_stmt = occ_stmt.where(OccupancyRecord.camera == camera)
        dwell_stmt = dwell_stmt.where(DwellVisitRecord.camera == camera)
        cross_stmt = cross_stmt.where(LineCrossingRecord.camera == camera)
    if days is not None and days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        occ_stmt = occ_stmt.where(OccupancyRecord.timestamp >= cutoff)
        dwell_stmt = dwell_stmt.where(DwellVisitRecord.entered_at >= cutoff)
        cross_stmt = cross_stmt.where(LineCrossingRecord.timestamp >= cutoff)

    occ_rows = session.scalars(occ_stmt).all()
    dwell_rows = session.scalars(dwell_stmt).all()
    cross_rows = session.scalars(cross_stmt).all()

    occ_data = []
    for r in occ_rows:
        item = {
            "timestamp": _to_local_iso(r.timestamp, tz),
            "time_s": r.time_s,
            "customers": r.customers,
            "staff": r.staff,
        }
        if r.queue is not None:
            item["queue"] = r.queue
        if r.entries is not None:
            item["entries"] = r.entries
        if r.exits is not None:
            item["exits"] = r.exits
        occ_data.append(item)

    dwell_data = [
        {
            "zone": r.zone,
            "track_id": r.track_id,
            "entered_at": _to_local_iso(r.entered_at, tz),
            "exited_at": _to_local_iso(r.exited_at, tz),
            "enter_time_s": r.enter_time_s,
            "exit_time_s": r.exit_time_s,
            "duration_s": r.duration_s,
        }
        for r in dwell_rows
    ]

    cross_data = [
        {
            "timestamp": _to_local_iso(r.timestamp, tz),
            "frame_index": r.frame_index,
            "track_id": r.track_id,
            "direction": r.direction,
            "time_s": r.time_s,
        }
        for r in cross_rows
    ]

    return pd.DataFrame(occ_data), pd.DataFrame(dwell_data), pd.DataFrame(cross_data)


def create_app(
    database_url: str | None = None,
    *,
    dashboard_user: str | None = None,
    dashboard_password: str | None = None,
) -> FastAPI:
    engine = create_db_engine(database_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)

    auth_user = (
        dashboard_user
        if dashboard_user is not None
        else os.environ.get("DASHBOARD_USER", "admin")
    )
    auth_password = (
        dashboard_password
        if dashboard_password is not None
        else os.environ.get("DASHBOARD_PASSWORD", "")
    )
    with SessionLocal() as startup_db:
        has_startup_users = (
            startup_db.scalars(
                select(DashboardUser.id).where(DashboardUser.is_active.is_(True)).limit(1)
            ).first()
            is not None
        )
    if not auth_password and not has_startup_users:
        logger.warning(
            "Dashboard running WITHOUT authentication. Set DASHBOARD_PASSWORD in .env "
            "or create users with `python -m src.backend.auth`."
        )
    security = HTTPBasic(auto_error=False)

    def get_db():
        with SessionLocal() as session:
            yield session

    def get_current_user(
        credentials: HTTPBasicCredentials | None = Depends(security),
        db: Session = Depends(get_db),
    ) -> dict[str, str]:
        has_db_users = (
            db.scalars(
                select(DashboardUser.id).where(DashboardUser.is_active.is_(True)).limit(1)
            ).first()
            is not None
        )
        if has_db_users:
            if credentials is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required",
                    headers={"WWW-Authenticate": "Basic"},
                )
            user = db.scalars(
                select(DashboardUser).where(
                    DashboardUser.username == credentials.username,
                    DashboardUser.is_active.is_(True),
                )
            ).first()
            if user is None or not verify_password(credentials.password, user.password_hash):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid credentials",
                    headers={"WWW-Authenticate": "Basic"},
                )
            return {"username": user.username, "department": user.department}

        if not auth_password:
            return {"username": "anonymous", "department": "all"}
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Basic"},
            )
        user_ok = secrets.compare_digest(credentials.username.encode(), auth_user.encode())
        pass_ok = secrets.compare_digest(credentials.password.encode(), auth_password.encode())
        if not (user_ok and pass_ok):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid credentials",
                headers={"WWW-Authenticate": "Basic"},
            )
        return {"username": auth_user, "department": "all"}

    fastapi_app = FastAPI(title="Remas CCTV Analytics API", version="0.7.0")
    fastapi_app.mount("/static", StaticFiles(directory=DASHBOARD_STATIC_DIR), name="static")

    @fastapi_app.get("/health")
    def health():
        return {"status": "ok"}

    @fastapi_app.get("/api/me")
    def me(current_user: dict[str, str] = Depends(get_current_user)):
        return current_user

    @fastapi_app.get("/api/branches", dependencies=[Depends(get_current_user)])
    def list_branches(db: Session = Depends(get_db)):
        occ_branches = set(db.scalars(select(OccupancyRecord.branch).distinct()).all())
        issue_branches = set(db.scalars(select(OperationalIssueRecord.branch).distinct()).all())
        return {"branches": sorted(occ_branches | issue_branches)}

    @fastapi_app.get("/api/fleet", dependencies=[Depends(get_current_user)])
    def list_fleet(db: Session = Depends(get_db)):
        occ_pairs = set(
            db.execute(select(OccupancyRecord.branch, OccupancyRecord.camera).distinct()).all()
        )
        issue_pairs = set(
            db.execute(
                select(OperationalIssueRecord.branch, OperationalIssueRecord.camera).distinct()
            ).all()
        )
        all_pairs = sorted(occ_pairs | issue_pairs)
        branches = sorted({branch_name for branch_name, _ in all_pairs})
        return {
            "branches": branches,
            "cameras": [{"branch": b, "camera": c} for b, c in all_pairs],
        }

    @fastapi_app.get("/api/cameras", dependencies=[Depends(get_current_user)])
    def list_cameras(
        branch: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ):
        stmt = select(OccupancyRecord.camera).distinct().order_by(OccupancyRecord.camera)
        if branch:
            stmt = stmt.where(OccupancyRecord.branch == branch)
        return {"cameras": list(db.scalars(stmt).all())}

    @fastapi_app.get("/api/live", dependencies=[Depends(get_current_user)])
    def live_snapshot(
        branch: str | None = Query(default=None),
        camera: str | None = Query(default=None),
        tz: str = Query(default=DEFAULT_TZ),
        db: Session = Depends(get_db),
    ):
        _validate_tz(tz)
        if camera:
            stmt = select(OccupancyRecord).order_by(desc(OccupancyRecord.timestamp)).limit(1)
            if branch:
                stmt = stmt.where(OccupancyRecord.branch == branch)
            stmt = stmt.where(OccupancyRecord.camera == camera)
            row = db.scalars(stmt).first()
            if row is None:
                return {"branch": branch, "camera": camera, "has_data": False}
            return {
                "has_data": True,
                "branch": row.branch,
                "camera": row.camera,
                "timestamp": _to_local_iso(row.timestamp, tz),
                "customers": row.customers,
                "staff": row.staff,
                "queue": row.queue,
                "entries": row.entries,
                "exits": row.exits,
            }

        # Single grouped-max query: fetch latest sample per (branch, camera) without N+1.
        latest_subq = (
            select(
                OccupancyRecord.branch.label("branch"),
                OccupancyRecord.camera.label("camera"),
                func.max(OccupancyRecord.timestamp).label("max_ts"),
            )
            .group_by(OccupancyRecord.branch, OccupancyRecord.camera)
        )
        if branch:
            latest_subq = latest_subq.where(OccupancyRecord.branch == branch)
        latest_subq = latest_subq.subquery()

        latest_rows = list(
            db.scalars(
                select(OccupancyRecord)
                .join(
                    latest_subq,
                    and_(
                        OccupancyRecord.branch == latest_subq.c.branch,
                        OccupancyRecord.camera == latest_subq.c.camera,
                        OccupancyRecord.timestamp == latest_subq.c.max_ts,
                    ),
                )
                .order_by(OccupancyRecord.branch, OccupancyRecord.camera)
            ).all()
        )
        if not latest_rows:
            return {"branch": branch, "camera": None, "has_data": False}

        if len(latest_rows) == 1:
            single = latest_rows[0]
            return {
                "has_data": True,
                "branch": single.branch,
                "camera": single.camera,
                "cameras_reporting": 1,
                "timestamp": _to_local_iso(single.timestamp, tz),
                "customers": single.customers,
                "staff": single.staff,
                "queue": single.queue,
                "entries": single.entries,
                "exits": single.exits,
            }

        def _sum_optional(values: list[int | None]) -> int | None:
            present = [v for v in values if v is not None]
            return sum(present) if present else None

        newest_row = max(
            latest_rows,
            key=lambda r: (
                r.timestamp.replace(tzinfo=timezone.utc)
                if r.timestamp.tzinfo is None
                else r.timestamp.astimezone(timezone.utc)
            ),
        )
        return {
            "has_data": True,
            "branch": branch,
            "camera": None,
            "cameras_reporting": len(latest_rows),
            "timestamp": _to_local_iso(newest_row.timestamp, tz),
            "customers": sum(r.customers for r in latest_rows),
            "staff": sum(r.staff for r in latest_rows),
            "queue": _sum_optional([r.queue for r in latest_rows]),
            "entries": _sum_optional([r.entries for r in latest_rows]),
            "exits": _sum_optional([r.exits for r in latest_rows]),
            "per_camera": [
                {
                    "branch": r.branch,
                    "camera": r.camera,
                    "timestamp": _to_local_iso(r.timestamp, tz),
                    "customers": r.customers,
                    "staff": r.staff,
                    "queue": r.queue,
                }
                for r in latest_rows
            ],
        }

    @fastapi_app.get("/api/summary/daily", dependencies=[Depends(get_current_user)])
    def daily_summary(
        branch: str | None = Query(default=None),
        camera: str | None = Query(default=None),
        window: str = Query(default="24h"),
        days: int = Query(default=7, ge=1, le=365),
        tz: str = Query(default=DEFAULT_TZ),
        db: Session = Depends(get_db),
    ):
        _validate_tz(tz)
        occ_df, dwell_df, cross_df = _load_frames(db, camera, branch=branch, days=days, tz=tz)
        if occ_df.empty:
            return {"branch": branch, "window": window, "tz": tz, "days": days, "rows": []}
        try:
            result = build_report(occ_df, dwell_df, cross_df, window=window, tz=tz)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {
            "branch": branch,
            "window": window,
            "tz": tz,
            "days": days,
            "rows": result.summary.to_dict(orient="records"),
        }

    @fastapi_app.get("/api/hourly", dependencies=[Depends(get_current_user)])
    def hourly_breakdown(
        branch: str | None = Query(default=None),
        camera: str | None = Query(default=None),
        days: int = Query(default=7, ge=1, le=365),
        tz: str = Query(default=DEFAULT_TZ),
        db: Session = Depends(get_db),
    ):
        _validate_tz(tz)
        occ_df, dwell_df, cross_df = _load_frames(db, camera, branch=branch, days=days, tz=tz)
        if occ_df.empty:
            return {"branch": branch, "tz": tz, "days": days, "rows": []}
        result = build_report(occ_df, dwell_df, cross_df, window="24h", tz=tz)
        return {
            "branch": branch,
            "tz": tz,
            "days": days,
            "rows": result.hourly.to_dict(orient="records"),
        }

    @fastapi_app.get("/api/dwell", dependencies=[Depends(get_current_user)])
    def dwell_stats(
        branch: str | None = Query(default=None),
        camera: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        tz: str = Query(default=DEFAULT_TZ),
        db: Session = Depends(get_db),
    ):
        _validate_tz(tz)
        stmt = select(DwellVisitRecord).order_by(desc(DwellVisitRecord.entered_at)).limit(limit)
        if branch:
            stmt = stmt.where(DwellVisitRecord.branch == branch)
        if camera:
            stmt = stmt.where(DwellVisitRecord.camera == camera)
        rows = db.scalars(stmt).all()
        durations = [r.duration_s for r in rows]
        return {
            "count": len(rows),
            "avg_duration_s": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "max_duration_s": round(max(durations), 2) if durations else 0.0,
            "visits": [
                {
                    "branch": r.branch,
                    "camera": r.camera,
                    "zone": r.zone,
                    "track_id": r.track_id,
                    "entered_at": _to_local_iso(r.entered_at, tz),
                    "exited_at": _to_local_iso(r.exited_at, tz),
                    "duration_s": r.duration_s,
                }
                for r in rows
            ],
        }

    @fastapi_app.get("/api/issues")
    def list_issues(
        branch: str | None = Query(default=None),
        camera: str | None = Query(default=None),
        department: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        tz: str = Query(default=DEFAULT_TZ),
        current_user: dict[str, str] = Depends(get_current_user),
        db: Session = Depends(get_db),
    ):
        _validate_tz(tz)
        user_dept = current_user["department"]
        if user_dept != "all":
            if department is not None and department != user_dept:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Access restricted to department '{user_dept}'",
                )
            effective_department = user_dept
        else:
            effective_department = department

        stmt = select(OperationalIssueRecord).order_by(desc(OperationalIssueRecord.started_at)).limit(limit)
        if branch:
            stmt = stmt.where(OperationalIssueRecord.branch == branch)
        if camera:
            stmt = stmt.where(OperationalIssueRecord.camera == camera)
        if effective_department:
            stmt = stmt.where(OperationalIssueRecord.department == effective_department)
        rows = db.scalars(stmt).all()
        return {
            "department_scope": user_dept,
            "count": len(rows),
            "issues": [
                {
                    "branch": r.branch,
                    "camera": r.camera,
                    "issue_type": r.issue_type,
                    "department": r.department,
                    "severity": r.severity,
                    "started_at": _to_local_iso(r.started_at, tz),
                    "ended_at": _to_local_iso(r.ended_at, tz),
                    "duration_s": r.duration_s,
                    "details": r.details,
                }
                for r in rows
            ],
        }

    @fastapi_app.get("/", response_class=HTMLResponse, dependencies=[Depends(get_current_user)])
    def dashboard():
        return DASHBOARD_INDEX_PATH.read_text(encoding="utf-8")

    return fastapi_app


load_dotenv(PROJECT_ROOT / ".env")
app = create_app()
