"""Generate daily (24h), 12h shift, or hourly business reports from streaming CSVs.

Usage:
    # Daily summary (default 24h) + peak hours table:
    python -m tools.report --occupancy data/output/tracked_video.occupancy.csv

    # Include dwell/waiting time metrics + save CSVs:
    python -m tools.report ^
        --occupancy data/output/tracked_video.occupancy.csv ^
        --dwell data/output/tracked_video.dwell.csv ^
        --window 24h ^
        --out data/output/daily_report.csv ^
        --hourly-out data/output/hourly_report.csv

    # 12-hour shift summary starting at 08:00 / 20:00:
    python -m tools.report --occupancy data/output/tracked_video.occupancy.csv --window 12h --shift-start-hour 8
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

DEFAULT_TZ = "Africa/Cairo"


@dataclass(frozen=True)
class ReportResult:
    summary: pd.DataFrame
    hourly: pd.DataFrame


def _parse_window_hours(window: str) -> int:
    text = window.strip().lower()
    if text.endswith("h") and text[:-1].isdigit():
        hours = int(text[:-1])
        if hours > 0:
            return hours
    raise ValueError(f"Invalid --window {window!r}; expected positive hours like '24h', '12h', or '1h'")


def _assign_window_start(
    timestamps: pd.Series,
    window_hours: int,
    shift_start_hour: int = 0,
) -> pd.Series:
    """Map each timestamp to the start of its `window_hours` bucket aligned to `shift_start_hour`."""
    local_naive = timestamps.dt.tz_localize(None) if timestamps.dt.tz is not None else timestamps
    offset = pd.Timedelta(hours=shift_start_hour)
    shifted = local_naive - offset
    floored = shifted.dt.floor(f"{window_hours}h")
    return floored + offset


def _parse_timestamps_dst_safe(series: pd.Series, tz_name: str = DEFAULT_TZ) -> pd.Series:
    """Parse ISO-8601 timestamps safely across DST transitions using an IANA timezone."""
    parsed_utc = pd.to_datetime(series, utc=True)
    return parsed_utc.dt.tz_convert(ZoneInfo(tz_name))


def build_report(
    occupancy_df: pd.DataFrame,
    dwell_df: pd.DataFrame | None = None,
    crossings_df: pd.DataFrame | None = None,
    *,
    window: str = "24h",
    shift_start_hour: int = 0,
    customer_col: str = "customers",
    tz: str = DEFAULT_TZ,
) -> ReportResult:
    """Aggregate per-second occupancy + dwell (+ optional crossings) CSVs into window summaries."""
    window_hours = _parse_window_hours(window)
    if not (0 <= shift_start_hour <= 23):
        raise ValueError(f"--shift-start-hour must be between 0 and 23; got {shift_start_hour}")

    if occupancy_df.empty:
        return ReportResult(summary=pd.DataFrame(), hourly=pd.DataFrame())

    occ = occupancy_df.copy()
    if "timestamp" in occ.columns:
        occ["_ts"] = _parse_timestamps_dst_safe(occ["timestamp"], tz)
    elif "time_s" in occ.columns:
        base = pd.Timestamp.now().normalize()
        occ["_ts"] = base + pd.to_timedelta(occ["time_s"], unit="s")
        occ["timestamp"] = occ["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        raise ValueError("Occupancy CSV must contain a 'timestamp' or 'time_s' column")
    occ = occ.sort_values("_ts")

    has_customers = customer_col in occ.columns
    has_staff = "staff" in occ.columns
    has_queue = "queue" in occ.columns
    has_entries = "entries" in occ.columns
    has_exits = "exits" in occ.columns

    # Hourly breakdown (peak hours analysis) on local wall-clock time so DST
    # fallback hours (e.g. Africa/Cairo 23:00) never raise AmbiguousTimeError.
    occ["_hour"] = occ["_ts"].dt.tz_localize(None).dt.floor("1h")
    hourly_rows: list[dict[str, object]] = []
    for hour_start, grp in occ.groupby("_hour", sort=True):
        row: dict[str, object] = {
            "hour": hour_start.isoformat(),
            "samples": int(len(grp)),
        }
        if has_customers:
            row["customers_avg"] = round(float(grp[customer_col].mean()), 2)
            row["customers_peak"] = int(grp[customer_col].max())
        if has_queue:
            row["queue_avg"] = round(float(grp["queue"].mean()), 2)
            row["queue_peak"] = int(grp["queue"].max())
        if has_staff:
            row["staff_avg"] = round(float(grp["staff"].mean()), 2)
            row["staff_peak"] = int(grp["staff"].max())
        hourly_rows.append(row)
    hourly_df = pd.DataFrame(hourly_rows)

    # Prepare dwell DataFrame if provided
    dwell: pd.DataFrame | None = None
    if dwell_df is not None and not dwell_df.empty and "entered_at" in dwell_df.columns:
        dwell = dwell_df.copy()
        dwell["_ts"] = _parse_timestamps_dst_safe(dwell["entered_at"], tz)
        dwell["_win"] = _assign_window_start(dwell["_ts"], window_hours, shift_start_hour)

    # Prepare crossings DataFrame if provided (exact entry/exit counts without max-min undercounting)
    crossings: pd.DataFrame | None = None
    if (
        crossings_df is not None
        and not crossings_df.empty
        and "timestamp" in crossings_df.columns
        and "direction" in crossings_df.columns
    ):
        crossings = crossings_df.copy()
        crossings["_ts"] = _parse_timestamps_dst_safe(crossings["timestamp"], tz)
        crossings["_win"] = _assign_window_start(crossings["_ts"], window_hours, shift_start_hour)

    # Windowed summary (24h daily / 12h shift / 1h)
    occ["_win"] = _assign_window_start(occ["_ts"], window_hours, shift_start_hour)
    summary_rows: list[dict[str, object]] = []

    for win_start, grp in occ.groupby("_win", sort=True):
        win_end = win_start + pd.Timedelta(hours=window_hours)
        row = {
            "window_start": win_start.isoformat(),
            "window_end": win_end.isoformat(),
            "samples": int(len(grp)),
        }
        if has_customers:
            peak_idx = grp[customer_col].idxmax()
            row["customers_avg"] = round(float(grp[customer_col].mean()), 2)
            row["customers_peak"] = int(grp.loc[peak_idx, customer_col])
            row["customers_peak_at"] = str(grp.loc[peak_idx, "timestamp"])

            hour_means = grp.groupby("_hour")[customer_col].mean()
            peak_hour = hour_means.idxmax()
            row["peak_hour"] = peak_hour.strftime("%H:00")
            row["peak_hour_avg"] = round(float(hour_means.loc[peak_hour]), 2)

        if has_queue:
            row["queue_avg"] = round(float(grp["queue"].mean()), 2)
            row["queue_peak"] = int(grp["queue"].max())

        if has_staff:
            row["staff_avg"] = round(float(grp["staff"].mean()), 2)
            row["staff_peak"] = int(grp["staff"].max())

        if crossings is not None:
            w_cross = crossings[crossings["_win"] == win_start]
            row["entries"] = int((w_cross["direction"] == "entry").sum())
            row["exits"] = int((w_cross["direction"] == "exit").sum())
        else:
            if has_entries:
                row["entries"] = int(grp["entries"].max() - grp["entries"].min())
            if has_exits:
                row["exits"] = int(grp["exits"].max() - grp["exits"].min())

        if dwell is not None:
            w_dwell = dwell[dwell["_win"] == win_start]
            cust_dwell = w_dwell[w_dwell["zone"] == customer_col]
            # Label as dwell_visits (NOT unique customers) because occlusion/ID switches
            # can split one shopper into multiple track visits.
            row["dwell_visits"] = int(len(cust_dwell))
            row["dwell_avg_s"] = round(float(cust_dwell["duration_s"].mean()), 2) if len(cust_dwell) else 0.0
            row["dwell_max_s"] = round(float(cust_dwell["duration_s"].max()), 2) if len(cust_dwell) else 0.0
            if has_queue or (w_dwell["zone"] == "queue").any():
                q_dwell = w_dwell[w_dwell["zone"] == "queue"]
                row["queue_wait_visits"] = int(len(q_dwell))
                row["queue_wait_avg_s"] = round(float(q_dwell["duration_s"].mean()), 2) if len(q_dwell) else 0.0
                row["queue_wait_max_s"] = round(float(q_dwell["duration_s"].max()), 2) if len(q_dwell) else 0.0

        summary_rows.append(row)

    return ReportResult(summary=pd.DataFrame(summary_rows), hourly=hourly_df)


def format_report_tables(result: ReportResult, window: str) -> str:
    if result.summary.empty:
        return "No occupancy data found."
    lines = [
        f"=== Summary ({window}) ===",
        result.summary.to_string(index=False),
        "",
        "=== Hourly Breakdown (Peak Hours) ===",
        result.hourly.to_string(index=False),
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate daily / 12h / hourly CCTV business reports")
    parser.add_argument("--occupancy", type=Path, required=True, help="path to *.occupancy.csv")
    parser.add_argument(
        "--dwell",
        type=Path,
        default=None,
        help="optional path to *.dwell.csv (auto-detected next to occupancy CSV if omitted)",
    )
    parser.add_argument(
        "--crossings",
        type=Path,
        default=None,
        help="optional path to *.crossings.csv (auto-detected next to occupancy CSV if omitted)",
    )
    parser.add_argument(
        "--window",
        default="24h",
        help="summary window size: 24h (daily, default), 12h (shift), or 1h",
    )
    parser.add_argument(
        "--shift-start-hour",
        type=int,
        default=0,
        help="hour of day (0-23) where windows start (default: 0)",
    )
    parser.add_argument(
        "--tz",
        default=DEFAULT_TZ,
        help=f"IANA timezone for DST-safe windowing (default: {DEFAULT_TZ})",
    )
    parser.add_argument("--out", type=Path, default=None, help="optional CSV path for window summary")
    parser.add_argument("--hourly-out", type=Path, default=None, help="optional CSV path for hourly breakdown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    occupancy_df = pd.read_csv(args.occupancy)

    dwell_path = args.dwell
    if dwell_path is None:
        stem = args.occupancy.name.replace(".occupancy.csv", ".dwell.csv")
        candidate = args.occupancy.with_name(stem)
        if candidate != args.occupancy and candidate.is_file():
            dwell_path = candidate

    dwell_df = pd.read_csv(dwell_path) if (dwell_path is not None and dwell_path.is_file()) else None

    crossings_path = args.crossings
    if crossings_path is None:
        stem = args.occupancy.name.replace(".occupancy.csv", ".crossings.csv")
        candidate = args.occupancy.with_name(stem)
        if candidate != args.occupancy and candidate.is_file():
            crossings_path = candidate

    crossings_df = (
        pd.read_csv(crossings_path)
        if (crossings_path is not None and crossings_path.is_file())
        else None
    )
    result = build_report(
        occupancy_df,
        dwell_df,
        crossings_df,
        window=args.window,
        shift_start_hour=args.shift_start_hour,
        tz=args.tz,
    )

    print(format_report_tables(result, args.window))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.summary.to_csv(args.out, index=False)
        print(f"\nSaved summary CSV -> {args.out}")

    if args.hourly_out is not None:
        args.hourly_out.parent.mkdir(parents=True, exist_ok=True)
        result.hourly.to_csv(args.hourly_out, index=False)
        print(f"Saved hourly CSV  -> {args.hourly_out}")


if __name__ == "__main__":
    main()
