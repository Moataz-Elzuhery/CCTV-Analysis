"""Tests for Phase-5 daily / 12h shift / hourly business report tool."""

import pandas as pd
import pytest

from tools.report import build_report, format_report_tables


def _sample_occupancy() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"timestamp": "2026-12-21T09:00:00+02:00", "time_s": 0.0, "customers": 2, "queue": 1, "staff": 3},
            {"timestamp": "2026-12-21T09:30:00+02:00", "time_s": 1800.0, "customers": 4, "queue": 2, "staff": 3},
            {"timestamp": "2026-12-21T15:00:00+02:00", "time_s": 21600.0, "customers": 8, "queue": 5, "staff": 4},
            {"timestamp": "2026-12-21T15:30:00+02:00", "time_s": 23400.0, "customers": 10, "queue": 6, "staff": 4},
        ]
    )


def _sample_dwell() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "zone": "customers",
                "track_id": 1,
                "entered_at": "2026-12-21T09:05:00+02:00",
                "exited_at": "2026-12-21T09:07:00+02:00",
                "enter_time_s": 300.0,
                "exit_time_s": 420.0,
                "duration_s": 120.0,
            },
            {
                "zone": "queue",
                "track_id": 1,
                "entered_at": "2026-12-21T09:06:00+02:00",
                "exited_at": "2026-12-21T09:06:45+02:00",
                "enter_time_s": 360.0,
                "exit_time_s": 405.0,
                "duration_s": 45.0,
            },
            {
                "zone": "customers",
                "track_id": 2,
                "entered_at": "2026-12-21T15:10:00+02:00",
                "exited_at": "2026-12-21T15:13:00+02:00",
                "enter_time_s": 22200.0,
                "exit_time_s": 22380.0,
                "duration_s": 180.0,
            },
        ]
    )


def test_build_report_daily_24h_summary_and_peak_hour():
    result = build_report(_sample_occupancy(), _sample_dwell(), window="24h")

    assert len(result.summary) == 1
    row = result.summary.iloc[0]
    assert row["customers_avg"] == 6.0
    assert row["customers_peak"] == 10
    assert row["customers_peak_at"] == "2026-12-21T15:30:00+02:00"
    assert row["peak_hour"] == "15:00"
    assert row["peak_hour_avg"] == 9.0
    assert row["queue_peak"] == 6
    assert row["dwell_visits"] == 2
    assert row["dwell_avg_s"] == 150.0
    assert row["dwell_max_s"] == 180.0
    assert row["queue_wait_avg_s"] == 45.0

    assert len(result.hourly) == 2
    assert "=== Summary (24h) ===" in format_report_tables(result, "24h")


def test_build_report_12h_shift_splits_morning_and_evening():
    result = build_report(_sample_occupancy(), _sample_dwell(), window="12h", shift_start_hour=0)

    assert len(result.summary) == 2
    morning, evening = result.summary.iloc[0], result.summary.iloc[1]
    assert morning["customers_peak"] == 4
    assert morning["dwell_visits"] == 1
    assert evening["customers_peak"] == 10
    assert evening["dwell_visits"] == 1


def test_build_report_rejects_invalid_window():
    with pytest.raises(ValueError, match="window"):
        build_report(_sample_occupancy(), window="abc")
