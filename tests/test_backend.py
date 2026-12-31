"""Tests for Phase-6 backend: idempotent CSV ingest, FastAPI endpoints, and dashboard."""

import pandas as pd
from fastapi.testclient import TestClient

from src.backend.api import create_app
from src.backend.db import create_db_engine, init_db, make_session_factory
from src.backend.ingest import ingest_csv_bundle


def _write_sample_csvs(tmp_path):
    occ = tmp_path / "cam04.occupancy.csv"
    pd.DataFrame(
        [
            {"timestamp": "2026-12-22T10:00:00+02:00", "time_s": 0.0, "customers": 3, "staff": 2},
            {"timestamp": "2026-12-22T10:30:00+02:00", "time_s": 1800.0, "customers": 6, "staff": 2},
            {"timestamp": "2026-12-22T15:00:00+02:00", "time_s": 18000.0, "customers": 9, "staff": 3},
        ]
    ).to_csv(occ, index=False)

    events = tmp_path / "cam04.events.csv"
    pd.DataFrame(
        [
            {"timestamp": "2026-12-22T10:00:00+02:00", "frame_index": 1, "zone": "customers", "count": 3, "time_s": 0.0},
            {"timestamp": "2026-12-22T15:00:00+02:00", "frame_index": 900, "zone": "customers", "count": 9, "time_s": 18000.0},
        ]
    ).to_csv(events, index=False)

    dwell = tmp_path / "cam04.dwell.csv"
    pd.DataFrame(
        [
            {
                "zone": "customers",
                "track_id": 1,
                "entered_at": "2026-12-22T10:05:00+02:00",
                "exited_at": "2026-12-22T10:06:00+02:00",
                "enter_time_s": 300.0,
                "exit_time_s": 360.0,
                "duration_s": 60.0,
            }
        ]
    ).to_csv(dwell, index=False)

    crossings = tmp_path / "cam04.crossings.csv"
    pd.DataFrame(
        [
            {"timestamp": "2026-12-22T10:01:00+02:00", "frame_index": 6, "track_id": 1, "direction": "entry", "time_s": 60.0},
            {"timestamp": "2026-12-22T10:05:00+02:00", "frame_index": 30, "track_id": 2, "direction": "entry", "time_s": 300.0},
            {"timestamp": "2026-12-22T10:10:00+02:00", "frame_index": 60, "track_id": 1, "direction": "exit", "time_s": 600.0},
        ]
    ).to_csv(crossings, index=False)
    return occ


def test_ingest_is_idempotent_and_api_returns_analytics(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    occ_csv = _write_sample_csvs(tmp_path)

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)

    with SessionLocal() as session:
        first = ingest_csv_bundle(session, "cam04", occ_csv)
        second = ingest_csv_bundle(session, "cam04", occ_csv)

    assert (first.occupancy, first.events, first.dwell, first.crossings) == (3, 2, 1, 3)
    # Re-running ingest on the same CSVs must insert 0 duplicates
    assert (second.occupancy, second.events, second.dwell, second.crossings) == (0, 0, 0, 0)

    client = TestClient(create_app(db_url))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/cameras").json() == {"cameras": ["cam04"]}

    live = client.get("/api/live?camera=cam04").json()
    assert live["has_data"] is True
    assert live["customers"] == 9
    assert live["staff"] == 3
    # SQLite stores naive UTC; API must convert back to Africa/Cairo (+02:00 in Dec)
    assert live["timestamp"].startswith("2026-12-22T15:00:00")
    assert live["timestamp"].endswith("+02:00")

    summary = client.get("/api/summary/daily?camera=cam04&window=24h&days=365").json()
    assert len(summary["rows"]) == 1
    row = summary["rows"][0]
    assert row["customers_peak"] == 9
    assert row["peak_hour"] == "15:00"
    assert row["entries"] == 2
    assert row["exits"] == 1
    assert row["dwell_avg_s"] == 60.0
    assert "total_customers" not in row

    hourly = client.get("/api/hourly?camera=cam04&days=365").json()
    assert len(hourly["rows"]) == 2

    dwell = client.get("/api/dwell?camera=cam04").json()
    assert dwell["count"] == 1
    assert dwell["avg_duration_s"] == 60.0
    assert dwell["visits"][0]["entered_at"].endswith("+02:00")

    html = client.get("/")
    assert html.status_code == 200
    assert 'dir="rtl"' in html.text


def test_incremental_ingest_reads_only_newly_appended_rows(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'inc.db').as_posix()}"
    state_file = tmp_path / "ingest_state.json"
    occ_csv = tmp_path / "cam04.occupancy.csv"
    occ_csv.write_text(
        "timestamp,time_s,customers,staff\n"
        "2026-12-22T10:00:00+02:00,0.0,2,1\n",
        encoding="utf-8",
    )

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)

    with SessionLocal() as session:
        s1 = ingest_csv_bundle(session, "cam04", occ_csv, state_path=state_file)
        assert s1.occupancy == 1
        assert state_file.is_file()

        # No new lines -> 0 inserted
        s2 = ingest_csv_bundle(session, "cam04", occ_csv, state_path=state_file)
        assert s2.occupancy == 0

        # Append 1 new line -> only that 1 row is read & inserted
        with occ_csv.open("a", encoding="utf-8") as fh:
            fh.write("2026-12-22T10:01:00+02:00,60.0,4,1\n")
        s3 = ingest_csv_bundle(session, "cam04", occ_csv, state_path=state_file)
        assert s3.occupancy == 1


def test_dashboard_basic_auth_protects_routes_when_password_is_set(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'auth.db').as_posix()}"
    client = TestClient(create_app(db_url, dashboard_user="admin", dashboard_password="secret"))

    # /health stays open for Docker/k8s probes
    assert client.get("/health").status_code == 200

    # Protected routes reject anonymous or wrong password
    assert client.get("/").status_code == 401
    assert client.get("/api/live").status_code == 401
    assert client.get("/api/live", auth=("admin", "wrong")).status_code == 401

    # Valid credentials succeed
    assert client.get("/", auth=("admin", "secret")).status_code == 200
    assert client.get("/api/live", auth=("admin", "secret")).status_code == 200


def test_issues_ingest_and_department_filter_api(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'issues.db').as_posix()}"
    occ_csv = _write_sample_csvs(tmp_path)
    issues_csv = tmp_path / "cam04.issues.csv"
    pd.DataFrame(
        [
            {
                "issue_type": "cashier_absent",
                "department": "operations",
                "severity": "warning",
                "started_at": "2026-12-22T10:10:00+02:00",
                "ended_at": "2026-12-22T10:10:45+02:00",
                "duration_s": 45.0,
                "details": "Cashier absent for 45.0s",
            },
            {
                "issue_type": "queue_congestion",
                "department": "customer_service",
                "severity": "critical",
                "started_at": "2026-12-22T15:00:00+02:00",
                "ended_at": "2026-12-22T15:00:30+02:00",
                "duration_s": 30.0,
                "details": "Queue congestion for 30.0s (peak=6)",
            },
        ]
    ).to_csv(issues_csv, index=False)

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        first = ingest_csv_bundle(session, "cam04", occ_csv)
        second = ingest_csv_bundle(session, "cam04", occ_csv)
    assert first.issues == 2
    assert second.issues == 0

    client = TestClient(create_app(db_url))
    all_issues = client.get("/api/issues?camera=cam04").json()
    assert all_issues["count"] == 2
    ops_only = client.get("/api/issues?camera=cam04&department=operations").json()
    assert ops_only["count"] == 1
    assert ops_only["issues"][0]["issue_type"] == "cashier_absent"


def test_multi_user_rbac_scopes_issues_by_department(tmp_path):
    from src.backend.auth import create_or_update_user, hash_password, verify_password

    h = hash_password("Pass!123")
    assert verify_password("Pass!123", h) is True
    assert verify_password("wrong", h) is False

    db_url = f"sqlite:///{(tmp_path / 'rbac.db').as_posix()}"
    occ_csv = _write_sample_csvs(tmp_path)
    issues_csv = tmp_path / "cam04.issues.csv"
    pd.DataFrame(
        [
            {
                "issue_type": "cashier_absent",
                "department": "operations",
                "severity": "warning",
                "started_at": "2026-12-22T10:10:00+02:00",
                "ended_at": "2026-12-22T10:10:45+02:00",
                "duration_s": 45.0,
                "details": "Cashier absent",
            },
            {
                "issue_type": "queue_congestion",
                "department": "customer_service",
                "severity": "critical",
                "started_at": "2026-12-22T15:00:00+02:00",
                "ended_at": "2026-12-22T15:00:30+02:00",
                "duration_s": 30.0,
                "details": "Queue congestion",
            },
        ]
    ).to_csv(issues_csv, index=False)

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        ingest_csv_bundle(session, "cam04", occ_csv)
        create_or_update_user(session, "admin", "admin_pw", "all")
        create_or_update_user(session, "ops_mgr", "ops_pw", "operations")
        create_or_update_user(session, "cs_mgr", "cs_pw", "customer_service")

    client = TestClient(create_app(db_url))

    # Anonymous & bad password rejected once DB users exist
    assert client.get("/api/issues").status_code == 401
    assert client.get("/api/issues", auth=("ops_mgr", "bad")).status_code == 401

    # Admin sees all departments
    assert client.get("/api/me", auth=("admin", "admin_pw")).json() == {
        "username": "admin", "department": "all"
    }
    assert client.get("/api/issues", auth=("admin", "admin_pw")).json()["count"] == 2

    # Operations manager sees ONLY operations issues; cross-department query -> 403
    ops_resp = client.get("/api/issues", auth=("ops_mgr", "ops_pw")).json()
    assert ops_resp["count"] == 1
    assert ops_resp["issues"][0]["department"] == "operations"
    assert client.get(
        "/api/issues?department=customer_service", auth=("ops_mgr", "ops_pw")
    ).status_code == 403

    # Customer service manager sees ONLY customer_service issues
    cs_resp = client.get("/api/issues", auth=("cs_mgr", "cs_pw")).json()
    assert cs_resp["count"] == 1
    assert cs_resp["issues"][0]["department"] == "customer_service"


def test_invalid_query_params_return_400_and_dashboard_escapes_html(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'sec.db').as_posix()}"
    occ_csv = _write_sample_csvs(tmp_path)

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        ingest_csv_bundle(session, "cam04", occ_csv)

    client = TestClient(create_app(db_url))
    assert client.get("/api/live?tz=Invalid/Timezone").status_code == 400
    assert client.get("/api/summary/daily?tz=Invalid/Timezone").status_code == 400
    assert client.get("/api/summary/daily?window=bad&days=365").status_code == 400

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "/static/styles.css" in html_resp.text
    assert "/static/app.js" in html_resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200

    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "function escapeHtml(" in app_js.text
    assert "escapeHtml(issueRow.details || '-')" in app_js.text

    assert client.get("/static/index.html").status_code == 404
