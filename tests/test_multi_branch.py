"""Tests for multi-branch and multi-camera fleet support across config, supervisor, DB, ingest, and API."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

from src.backend.api import create_app
from src.backend.auth import create_or_update_user
from src.backend.db import create_db_engine, init_db, make_session_factory
from src.backend.ingest import ingest_csv_bundle, ingest_fleet
from src.config import Settings
from src.fleet import CameraSpec, load_fleet_config, redact_source
from src.multi_camera import build_worker_command, build_worker_env


def _write_fleet_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_camera_csvs(
    output_dir: Path,
    camera_name: str,
    *,
    timestamp: str,
    customers: int,
    staff: int,
    department: str = "operations",
    issue_type: str = "cashier_absent",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    occ_csv = output_dir / f"{camera_name}.occupancy.csv"
    pd.DataFrame(
        [{"timestamp": timestamp, "time_s": 0.0, "customers": customers, "staff": staff}]
    ).to_csv(occ_csv, index=False)

    issues_csv = output_dir / f"{camera_name}.issues.csv"
    pd.DataFrame(
        [
            {
                "issue_type": issue_type,
                "department": department,
                "severity": "warning",
                "started_at": timestamp,
                "ended_at": timestamp,
                "duration_s": 30.0,
                "details": f"{camera_name} alert",
            }
        ]
    ).to_csv(issues_csv, index=False)
    return occ_csv


def test_load_fleet_config_filters_resolves_and_rejects_duplicates(tmp_path):
    manifest = _write_fleet_json(
        tmp_path / "fleet.json",
        {
            "output_root": str(tmp_path / "out"),
            "branches": [
                {
                    "branch": "mansoura",
                    "cameras": [
                        {
                            "name": "cam01",
                            "enabled": True,
                            "source_env": "TEST_RTSP_M1",
                            "source": "data/raw/fallback.mp4",
                            "process_fps": 6,
                        },
                        {
                            "name": "cam02",
                            "enabled": False,
                            "source": "rtsp://user:secret@10.0.0.2/stream1",
                        },
                    ],
                },
                {
                    "branch": "cairo",
                    "cameras": [
                        {
                            "name": "cam01",
                            "enabled": True,
                            "source": "rtsp://admin:pass123@10.0.0.9/main",
                        }
                    ],
                },
            ],
        },
    )

    enabled_specs = load_fleet_config(manifest)
    assert [spec.identifier for spec in enabled_specs] == ["mansoura/cam01", "cairo/cam01"]

    mansoura_only = load_fleet_config(manifest, branch_filter="mansoura")
    assert [spec.identifier for spec in mansoura_only] == ["mansoura/cam01"]

    all_specs = load_fleet_config(manifest, include_disabled=True)
    assert [spec.identifier for spec in all_specs] == [
        "mansoura/cam01",
        "mansoura/cam02",
        "cairo/cam01",
    ]

    # source_env overrides fallback literal source
    m1_spec = enabled_specs[0]
    assert m1_spec.resolve_source({"TEST_RTSP_M1": "rtsp://env:pw@10.0.0.5/s1"}) == "rtsp://env:pw@10.0.0.5/s1"
    assert m1_spec.resolve_source({}).endswith("fallback.mp4")

    # Credentials are redacted safely
    assert redact_source("rtsp://admin:pass123@10.0.0.9/main") == "rtsp://***@10.0.0.9/main"

    # Duplicate (branch, name) must raise
    bad_manifest = _write_fleet_json(
        tmp_path / "bad_fleet.json",
        {
            "branches": [
                {
                    "branch": "mansoura",
                    "cameras": [
                        {"name": "cam01", "source": "a.mp4"},
                        {"name": "cam01", "source": "b.mp4"},
                    ],
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="Duplicate camera identifier"):
        load_fleet_config(bad_manifest)


def test_build_worker_command_and_env(tmp_path):
    spec = CameraSpec(
        branch="cairo",
        name="cam02_kitchen",
        config_path=tmp_path / "cam02.json",
        source="rtsp://u:p@10.0.0.8/s1",
        source_env=None,
        output_dir=tmp_path / "out" / "cairo" / "cam02_kitchen",
        process_fps=6.0,
        model_path=tmp_path / "yolo26m.pt",
        ppe_model_path=tmp_path / "ppe.pt",
        staff_classifier_path=tmp_path / "staff_cls.pt",
    )

    command = build_worker_command(
        spec,
        source="rtsp://u:p@10.0.0.8/s1",
        headless=True,
        append=True,
        python_executable="python",
    )
    assert command[:7] == ["python", "-m", "src.main", "--branch", "cairo", "--camera", "cam02_kitchen"]
    assert "--headless" in command
    assert "--append" in command
    assert "--process-fps" in command and "6.0" in command

    env = build_worker_env(spec, base_env={})
    assert env["BRANCH_NAME"] == "cairo"
    assert env["CAMERA_NAME"] == "cam02_kitchen"
    assert env["PPE_MODEL_PATH"] == str(tmp_path / "ppe.pt")
    assert env["STAFF_CLASSIFIER_PATH"] == str(tmp_path / "staff_cls.pt")
    assert env["LOG_DIR"] == str(spec.output_dir / "logs")


def test_camera_config_loads_branch_and_name(tmp_path):
    config_file = tmp_path / "branch_cam.json"
    config_file.write_text(
        json.dumps(
            {
                "branch": "alexandria",
                "name": "cam03_door",
                "zones": {"customers": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]},
            }
        ),
        encoding="utf-8",
    )
    settings = Settings.from_env({"CAMERA_CONFIG": str(config_file)})
    assert settings.branch_name == "alexandria"
    assert settings.camera_name == "cam03_door"


def test_legacy_sqlite_table_gets_branch_column_on_init_db(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}"
    engine = create_db_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE occupancy_samples ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "camera VARCHAR(64), "
                "timestamp DATETIME, "
                "time_s FLOAT, "
                "customers INTEGER, "
                "staff INTEGER"
                ")"
            )
        )
        conn.execute(
            text(
                "INSERT INTO occupancy_samples (camera, timestamp, time_s, customers, staff) "
                "VALUES ('cam04', '2026-12-22 10:00:00', 0.0, 5, 2)"
            )
        )

    init_db(engine)
    column_names = {col["name"] for col in inspect(engine).get_columns("occupancy_samples")}
    assert "branch" in column_names

    with engine.connect() as conn:
        row = conn.execute(text("SELECT branch, camera, customers FROM occupancy_samples")).one()
    assert tuple(row) == ("default", "cam04", 5)


def test_multi_branch_ingest_and_api_filtering(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'fleet.db').as_posix()}"
    out_root = tmp_path / "fleet_out"

    # Same camera name (`cam01`) in two DIFFERENT branches must NOT collide.
    mansoura_c1 = _write_camera_csvs(
        out_root / "mansoura" / "cam01",
        "cam01",
        timestamp="2026-12-28T10:00:00+02:00",
        customers=4,
        staff=2,
        department="operations",
        issue_type="cashier_absent",
    )
    mansoura_c2 = _write_camera_csvs(
        out_root / "mansoura" / "cam02",
        "cam02",
        timestamp="2026-12-28T10:05:00+02:00",
        customers=3,
        staff=1,
        department="food_safety",
        issue_type="ppe_violation",
    )
    cairo_c1 = _write_camera_csvs(
        out_root / "cairo" / "cam01",
        "cam01",
        timestamp="2026-12-28T10:00:00+02:00",
        customers=6,
        staff=3,
        department="customer_service",
        issue_type="queue_congestion",
    )

    specs = [
        CameraSpec("mansoura", "cam01", None, str(mansoura_c1), None, mansoura_c1.parent),
        CameraSpec("mansoura", "cam02", None, str(mansoura_c2), None, mansoura_c2.parent),
        CameraSpec("cairo", "cam01", None, str(cairo_c1), None, cairo_c1.parent),
    ]

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)

    with SessionLocal() as session:
        first_stats = ingest_fleet(session, specs)
        second_stats = ingest_fleet(session, specs)
        create_or_update_user(session, "admin", "admin_pw", "all")
        create_or_update_user(session, "ops_mgr", "ops_pw", "operations")

    assert first_stats["mansoura/cam01"].occupancy == 1
    assert first_stats["mansoura/cam02"].occupancy == 1
    assert first_stats["cairo/cam01"].occupancy == 1
    assert second_stats["mansoura/cam01"].occupancy == 0
    assert second_stats["cairo/cam01"].occupancy == 0

    client = TestClient(create_app(db_url))

    assert client.get("/api/branches", auth=("admin", "admin_pw")).json() == {
        "branches": ["cairo", "mansoura"]
    }
    assert client.get("/api/cameras?branch=mansoura", auth=("admin", "admin_pw")).json() == {
        "cameras": ["cam01", "cam02"]
    }
    assert client.get("/api/cameras?branch=cairo", auth=("admin", "admin_pw")).json() == {
        "cameras": ["cam01"]
    }

    fleet = client.get("/api/fleet", auth=("admin", "admin_pw")).json()
    assert fleet["branches"] == ["cairo", "mansoura"]
    assert len(fleet["cameras"]) == 3

    # Branch-level live snapshot sums latest counts across mansoura/cam01 + mansoura/cam02
    mansoura_live = client.get("/api/live?branch=mansoura", auth=("admin", "admin_pw")).json()
    assert mansoura_live["has_data"] is True
    assert mansoura_live["cameras_reporting"] == 2
    assert mansoura_live["customers"] == 7
    assert mansoura_live["staff"] == 3

    # Whole-fleet live snapshot sums all 3 cameras
    all_live = client.get("/api/live", auth=("admin", "admin_pw")).json()
    assert all_live["cameras_reporting"] == 3
    assert all_live["customers"] == 13
    assert all_live["staff"] == 6

    # Single camera inside a specific branch
    cairo_c1_live = client.get(
        "/api/live?branch=cairo&camera=cam01", auth=("admin", "admin_pw")
    ).json()
    assert cairo_c1_live["branch"] == "cairo"
    assert cairo_c1_live["camera"] == "cam01"
    assert cairo_c1_live["customers"] == 6

    # Summary filters cleanly by branch
    cairo_summary = client.get(
        "/api/summary/daily?branch=cairo&days=365", auth=("admin", "admin_pw")
    ).json()
    assert cairo_summary["rows"][0]["customers_peak"] == 6

    # Branch filter on issues + RBAC scoping still holds
    mansoura_issues = client.get(
        "/api/issues?branch=mansoura", auth=("admin", "admin_pw")
    ).json()
    assert mansoura_issues["count"] == 2
    assert {item["branch"] for item in mansoura_issues["issues"]} == {"mansoura"}

    ops_issues = client.get("/api/issues?branch=mansoura", auth=("ops_mgr", "ops_pw")).json()
    assert ops_issues["count"] == 1
    assert ops_issues["issues"][0]["department"] == "operations"
    assert (
        client.get(
            "/api/issues?branch=mansoura&department=food_safety", auth=("ops_mgr", "ops_pw")
        ).status_code
        == 403
    )

    # Also verify direct ingest_csv_bundle with explicit branch
    with SessionLocal() as session:
        dup = ingest_csv_bundle(session, "cam01", cairo_c1, branch="cairo")
    assert dup.occupancy == 0


def test_simultaneous_ppe_violations_with_distinct_details_are_both_stored(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'sim_issues.db').as_posix()}"
    out_dir = tmp_path / "mansoura" / "cam04"
    out_dir.mkdir(parents=True, exist_ok=True)
    occ_csv = out_dir / "cam04.occupancy.csv"
    pd.DataFrame(
        [{"timestamp": "2026-12-28T10:00:00+02:00", "time_s": 0.0, "customers": 2, "staff": 2}]
    ).to_csv(occ_csv, index=False)
    issues_csv = out_dir / "cam04.issues.csv"
    pd.DataFrame(
        [
            {
                "issue_type": "ppe_violation",
                "department": "food_safety",
                "severity": "critical",
                "started_at": "2026-12-28T10:00:00+02:00",
                "ended_at": "2026-12-28T10:00:15+02:00",
                "duration_s": 15.0,
                "details": "Staff #1 missing mask for 15.0s",
            },
            {
                "issue_type": "ppe_violation",
                "department": "food_safety",
                "severity": "warning",
                "started_at": "2026-12-28T10:00:00+02:00",
                "ended_at": "2026-12-28T10:00:15+02:00",
                "duration_s": 15.0,
                "details": "Staff #1 missing hair_cover for 15.0s",
            },
        ]
    ).to_csv(issues_csv, index=False)

    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        first = ingest_csv_bundle(session, "cam04", occ_csv, branch="mansoura")
        second = ingest_csv_bundle(session, "cam04", occ_csv, branch="mansoura")

    assert first.issues == 2
    assert second.issues == 0


def test_legacy_unique_constraint_without_branch_logs_warning(tmp_path, caplog):
    import logging

    db_url = f"sqlite:///{(tmp_path / 'legacy_uq.db').as_posix()}"
    engine = create_db_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE occupancy_samples ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "camera VARCHAR(64), "
                "timestamp DATETIME, "
                "time_s FLOAT, "
                "customers INTEGER, "
                "staff INTEGER, "
                "CONSTRAINT uq_occupancy_cam_ts UNIQUE (camera, timestamp)"
                ")"
            )
        )

    with caplog.at_level(logging.WARNING, logger="src.backend.db"):
        init_db(engine)

    assert any("does not include 'branch'" in rec.message for rec in caplog.records)
