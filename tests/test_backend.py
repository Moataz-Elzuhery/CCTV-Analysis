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

    summary = client.get("/api/summary/daily?camera=cam04&window=24h").json()
    assert len(summary["rows"]) == 1
    row = summary["rows"][0]
    assert row["customers_peak"] == 9
    assert row["peak_hour"] == "15:00"
    assert row["entries"] == 2
    assert row["exits"] == 1
    assert row["dwell_avg_s"] == 60.0

    hourly = client.get("/api/hourly?camera=cam04").json()
    assert len(hourly["rows"]) == 2

    dwell = client.get("/api/dwell?camera=cam04").json()
    assert dwell["count"] == 1
    assert dwell["avg_duration_s"] == 60.0

    html = client.get("/")
    assert html.status_code == 200
    assert 'dir="rtl"' in html.text
