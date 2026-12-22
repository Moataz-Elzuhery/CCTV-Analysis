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


def test_build_report_handles_mixed_dst_offsets():
    # Egypt DST fallback on 2026-10-30 00:00 (from +03:00 to +02:00)
    occ = pd.DataFrame(
        [
            {"timestamp": "2026-10-29T23:30:00+03:00", "time_s": 0.0, "customers": 3, "staff": 2},
            {"timestamp": "2026-10-30T00:30:00+02:00", "time_s": 3600.0, "customers": 5, "staff": 2},
        ]
    )
    result = build_report(occ, window="24h", tz="Africa/Cairo")
    assert len(result.summary) >= 1
    assert result.summary["customers_peak"].max() == 5
    # Verify hourly buckets use true Cairo local wall-clock hours (23:00 and 00:00, not shifted)
    hours = [pd.Timestamp(h).hour for h in result.hourly["hour"]]
    assert hours == [23, 0]


def test_build_report_uses_crossings_csv_for_exact_entries_and_exits():
    crossings = pd.DataFrame(
        [
            {"timestamp": "2026-12-21T09:00:05+02:00", "frame_index": 5, "track_id": 1, "direction": "entry", "time_s": 5.0},
            {"timestamp": "2026-12-21T09:01:00+02:00", "frame_index": 60, "track_id": 2, "direction": "entry", "time_s": 60.0},
            {"timestamp": "2026-12-21T09:05:00+02:00", "frame_index": 300, "track_id": 1, "direction": "exit", "time_s": 300.0},
        ]
    )
    result = build_report(_sample_occupancy(), crossings_df=crossings, window="24h")
    row = result.summary.iloc[0]
    assert row["entries"] == 2
    assert row["exits"] == 1
