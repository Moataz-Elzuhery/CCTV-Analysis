"""FastAPI backend + built-in Arabic RTL analytics dashboard (Phase 6).

Run locally (SQLite by default, or set DATABASE_URL for PostgreSQL):
    uvicorn src.backend.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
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
        return DASHBOARD_HTML

    return fastapi_app


DASHBOARD_HTML = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Remas CCTV Analytics — لوحة التحكم</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8;
      --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: "Segoe UI", Tahoma, sans-serif;
      background: var(--bg); color: var(--text); padding: 24px;
    }
    .header {
      display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
      justify-content: space-between; margin-bottom: 24px;
    }
    h1 { margin: 0; font-size: 22px; }
    .controls { display: flex; gap: 10px; align-items: center; }
    select, button {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 8px; font-size: 14px; cursor: pointer;
    }
    button:hover { border-color: var(--accent); }
    .kpis {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px;
    }
    .kpi-label { color: var(--muted); font-size: 13px; margin-bottom: 6px; }
    .kpi-value { font-size: 28px; font-weight: 700; }
    .kpi-sub { color: var(--muted); font-size: 12px; margin-top: 4px; }
    .section-title { margin: 0 0 14px; font-size: 16px; color: var(--accent); }
    .bars { display: flex; align-items: flex-end; gap: 10px; height: 180px; padding-top: 12px; }
    .bar-col { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 6px; min-width: 36px; }
    .bar-val { font-size: 12px; color: var(--text); }
    .bar {
      width: 100%; max-width: 56px; border-radius: 6px 6px 0 0;
      background: linear-gradient(180deg, var(--accent), #0284c7); min-height: 4px;
    }
    .bar-lbl { font-size: 11px; color: var(--muted); direction: ltr; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 10px 8px; text-align: right; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .empty { color: var(--muted); text-align: center; padding: 28px; }
    .grid-2 { display: grid; grid-template-columns: 1fr; gap: 16px; }
    @media (min-width: 960px) { .grid-2 { grid-template-columns: 1fr 1fr; } }
    .status { font-size: 12px; color: var(--green); }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>لوحة تحليل الكاميرات — Remas CCTV</h1>
      <div id="status" class="status">جارٍ التحميل...</div>
    </div>
    <div class="controls">
      <select id="branchSelect"><option value="">كل الفروع</option></select>
      <select id="cameraSelect"><option value="">كل الكاميرات</option></select>
      <select id="windowSelect">
        <option value="24h">يومي (24 ساعة)</option>
        <option value="12h">شيفت (12 ساعة)</option>
      </select>
      <button id="refreshBtn">تحديث الآن</button>
    </div>
  </div>

  <div class="kpis">
    <div class="card">
      <div class="kpi-label">الزبائن الآن</div>
      <div id="kpiLiveCust" class="kpi-value" style="color:var(--green)">-</div>
      <div id="kpiLiveTime" class="kpi-sub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">أعلى ذروة (Peak)</div>
      <div id="kpiPeakCust" class="kpi-value" style="color:var(--amber)">-</div>
      <div id="kpiPeakHour" class="kpi-sub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">الموظفين الآن</div>
      <div id="kpiLiveStaff" class="kpi-value" style="color:var(--accent)">-</div>
      <div id="kpiAvgStaff" class="kpi-sub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">متوسط مدة البقاء</div>
      <div id="kpiDwellAvg" class="kpi-value" style="color:var(--purple)">-</div>
      <div id="kpiDwellMax" class="kpi-sub">-</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 class="section-title">ساعات الذروة (متوسط الزبائن)</h2>
      <div id="hourlyChart" class="bars"><div class="empty">لا توجد بيانات بعد</div></div>
    </div>
    <div class="card">
      <h2 class="section-title">ملخص الفترات</h2>
      <div id="summaryTable"><div class="empty">لا توجد بيانات بعد</div></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <h2 class="section-title">المشكلات والتنبيهات التشغيلية</h2>
    <div id="issuesTable"><div class="empty">لا توجد مشكلات مسجّلة</div></div>
  </div>

  <script>
    const branchSel = document.getElementById('branchSelect');
    const camSel = document.getElementById('cameraSelect');
    const winSel = document.getElementById('windowSelect');
    const statusEl = document.getElementById('status');

    function escapeHtml(value) {
      return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    async function fetchJson(url) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    }

    async function loadBranches() {
      const data = await fetchJson('/api/branches');
      const current = branchSel.value;
      branchSel.innerHTML = '<option value="">كل الفروع</option>';
      for (const b of data.branches) {
        const opt = document.createElement('option');
        opt.value = b; opt.textContent = b;
        branchSel.appendChild(opt);
      }
      if (data.branches.includes(current)) branchSel.value = current;
    }

    async function loadCameras() {
      const branchQuery = branchSel.value ? `?branch=${encodeURIComponent(branchSel.value)}` : '';
      const data = await fetchJson('/api/cameras' + branchQuery);
      const current = camSel.value;
      camSel.innerHTML = '<option value="">كل الكاميرات</option>';
      for (const cam of data.cameras) {
        const opt = document.createElement('option');
        opt.value = cam; opt.textContent = cam;
        camSel.appendChild(opt);
      }
      if (data.cameras.includes(current)) camSel.value = current;
    }

    function renderBars(rows) {
      const el = document.getElementById('hourlyChart');
      if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد بيانات بعد</div>'; return; }
      const maxVal = Math.max(...rows.map(r => r.customers_avg || 0), 1);
      el.innerHTML = rows.map(r => {
        const val = r.customers_avg ?? 0;
        const pct = Math.max(4, Math.round((val / maxVal) * 140));
        const hour = (r.hour || '').slice(11, 16) || r.hour;
        return `<div class="bar-col">
          <div class="bar-val">${escapeHtml(val)}</div>
          <div class="bar" style="height:${pct}px" title="الذروة: ${escapeHtml(r.customers_peak ?? '-')}"></div>
          <div class="bar-lbl">${escapeHtml(hour)}</div>
        </div>`;
      }).join('');
    }

    function renderSummary(rows) {
      const el = document.getElementById('summaryTable');
      if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد بيانات بعد</div>'; return; }
      const trs = rows.map(r => `<tr>
        <td style="direction:ltr">${escapeHtml((r.window_start || '').slice(0, 16).replace('T', ' '))}</td>
        <td>${escapeHtml(r.customers_avg ?? '-')}</td>
        <td>${escapeHtml(r.customers_peak ?? '-')}</td>
        <td style="direction:ltr">${escapeHtml(r.peak_hour ?? '-')}</td>
        <td>${escapeHtml(r.staff_avg ?? '-')}</td>
        <td>${escapeHtml(r.dwell_avg_s != null ? r.dwell_avg_s + 's' : '-')}</td>
        <td>${escapeHtml(r.entries ?? '-')}</td>
      </tr>`).join('');
      el.innerHTML = `<table>
        <thead><tr>
          <th>الفترة</th><th>متوسط الزبائن</th><th>الذروة</th>
          <th>ساعة الذروة</th><th>متوسط الموظفين</th><th>متوسط البقاء</th><th>الداخلين</th>
        </tr></thead>
        <tbody>${trs}</tbody>
      </table>`;
    }

    function renderIssues(rows) {
      const el = document.getElementById('issuesTable');
      if (!rows.length) { el.innerHTML = '<div class="empty">لا توجد مشكلات مسجّلة</div>'; return; }
      const trs = rows.map(r => {
        const badgeColor = r.severity === 'critical' ? '#ef4444' : '#f59e0b';
        return `<tr>
          <td style="direction:ltr">${escapeHtml((r.started_at || '').slice(0, 19).replace('T', ' '))}</td>
          <td style="direction:ltr">${escapeHtml(r.branch || 'default')} / ${escapeHtml(r.camera)}</td>
          <td><span style="color:${badgeColor};font-weight:600">${escapeHtml(r.severity)}</span></td>
          <td>${escapeHtml(r.department)}</td>
          <td>${escapeHtml(r.issue_type)}</td>
          <td>${escapeHtml(r.duration_s)}s</td>
          <td>${escapeHtml(r.details || '-')}</td>
        </tr>`;
      }).join('');
      el.innerHTML = `<table>
        <thead><tr>
          <th>الوقت</th><th>الفرع / الكاميرا</th><th>الخطورة</th><th>القسم</th><th>النوع</th><th>المدة</th><th>التفاصيل</th>
        </tr></thead>
        <tbody>${trs}</tbody>
      </table>`;
    }

    async function refresh() {
      try {
        const params = [];
        if (branchSel.value) params.push(`branch=${encodeURIComponent(branchSel.value)}`);
        if (camSel.value) params.push(`camera=${encodeURIComponent(camSel.value)}`);
        const q = params.length ? `?${params.join('&')}` : '';
        const qDays = `?days=2${params.length ? '&' + params.join('&') : ''}`;
        const qs = `?window=${winSel.value}&days=2${params.length ? '&' + params.join('&') : ''}`;
        const [me, live, summary, hourly, issues] = await Promise.all([
          fetchJson('/api/me'),
          fetchJson('/api/live' + q),
          fetchJson('/api/summary/daily' + qs),
          fetchJson('/api/hourly' + qDays),
          fetchJson('/api/issues' + q),
        ]);

        if (live.has_data) {
          document.getElementById('kpiLiveCust').textContent = live.customers;
          document.getElementById('kpiLiveStaff').textContent = live.staff;
          const tsText = (live.timestamp || '').slice(0, 19).replace('T', ' ');
          document.getElementById('kpiLiveTime').textContent = live.cameras_reporting > 1
            ? `${tsText} (${live.cameras_reporting} كاميرات)`
            : tsText;
        }
        const latest = summary.rows[summary.rows.length - 1];
        if (latest) {
          document.getElementById('kpiPeakCust').textContent = latest.customers_peak ?? '-';
          document.getElementById('kpiPeakHour').textContent = latest.peak_hour ? `ساعة الذروة: ${latest.peak_hour}` : '-';
          document.getElementById('kpiAvgStaff').textContent = latest.staff_avg != null ? `المتوسط: ${latest.staff_avg}` : '-';
          document.getElementById('kpiDwellAvg').textContent = latest.dwell_avg_s != null ? `${latest.dwell_avg_s}s` : '-';
          document.getElementById('kpiDwellMax').textContent = latest.dwell_max_s != null ? `الأطول: ${latest.dwell_max_s}s` : '-';
        }
        renderBars(hourly.rows);
        renderSummary(summary.rows);
        renderIssues(issues.issues || []);
        statusEl.textContent = `المستخدم: ${me.username} (${me.department}) | آخر تحديث: ${new Date().toLocaleTimeString('ar-EG')}`;
      } catch (err) {
        statusEl.textContent = 'خطأ في التحديث: ' + err.message;
      }
    }

    branchSel.addEventListener('change', async () => { camSel.value = ''; await loadCameras(); await refresh(); });
    camSel.addEventListener('change', refresh);
    winSel.addEventListener('change', refresh);
    document.getElementById('refreshBtn').addEventListener('click', async () => { await loadBranches(); await loadCameras(); await refresh(); });
    loadBranches().then(loadCameras).then(refresh);
    setInterval(refresh, 15000);
  </script>
</body>
</html>
"""

load_dotenv(PROJECT_ROOT / ".env")
app = create_app()
