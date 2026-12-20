"""Evaluate occupancy predictions against manual ground-truth counts.

Two subcommands:
  1) `template` — create a blank ground-truth CSV every N seconds (plus optional
     snapshot JPEGs so you can count people without scrubbing a video player):
       python -m tools.evaluate template --video data/raw/test.mp4 --every 5 --out data/eval/test_gt.csv --snapshots

  2) `compare` — compare `occupancy.csv` against one or more ground-truth CSVs
     and report MAE, Bias (pred - gt), Max Error, and Within-±1 accuracy:
       python -m tools.evaluate compare --gt data/eval/test_gt.csv --pred data/output/tracked_video.occupancy.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.video_reader import VideoReader


@dataclass(frozen=True)
class MetricSummary:
    metric: str
    samples: int
    mae: float
    bias: float
    max_error: int
    within_one_pct: float
    worst_timestamps: tuple[tuple[float, int, int], ...]  # (time_s, gt, pred)


def generate_template(
    video_source: str,
    output_csv: Path,
    every_seconds: float = 5.0,
    save_snapshots: bool = False,
) -> int:
    """Create a blank `time_s,customers,staff` CSV sampled every `every_seconds`."""
    if every_seconds <= 0:
        raise ValueError("every_seconds must be > 0")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    snap_dir = output_csv.parent / f"{output_csv.stem}_snapshots"
    if save_snapshots:
        snap_dir.mkdir(parents=True, exist_ok=True)

    timestamps: list[float] = []
    with VideoReader(video_source) as reader:
        info = reader.info
        stride = max(1, round(info.fps * every_seconds))
        for frame_index, frame in enumerate(reader.frames()):
            if frame_index % stride != 0:
                continue
            time_s = round(frame_index / info.fps, 2)
            timestamps.append(time_s)
            if save_snapshots:
                label = f"t={time_s:.1f}s"
                annotated = frame.copy()
                cv2.rectangle(annotated, (0, 0), (160, 36), (0, 0, 0), -1)
                cv2.putText(
                    annotated, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                )
                cv2.imwrite(str(snap_dir / f"t_{int(round(time_s)):04d}s.jpg"), annotated)

    df = pd.DataFrame({"time_s": timestamps, "customers": "", "staff": ""})
    df.to_csv(output_csv, index=False)
    return len(timestamps)


def evaluate_frames(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    tolerance_s: float = 1.0,
    skip_warmup_s: float = 0.0,
    columns: tuple[str, ...] = ("customers", "staff"),
) -> list[MetricSummary]:
    """Match each ground-truth timestamp to the nearest prediction and compute metrics."""
    if "time_s" not in gt_df.columns or "time_s" not in pred_df.columns:
        raise ValueError("Both CSV files must contain a 'time_s' column")
    if pred_df.empty:
        raise ValueError("Prediction CSV is empty")

    pred_times = pred_df["time_s"].to_numpy(dtype=float)
    active_cols = [c for c in columns if c in gt_df.columns and c in pred_df.columns]
    if not active_cols:
        raise ValueError(f"No matching columns to evaluate (expected any of {columns})")

    aligned_rows: list[dict[str, float]] = []
    for _, gt_row in gt_df.iterrows():
        gt_t = float(gt_row["time_s"])
        if gt_t < skip_warmup_s:
            continue
        nearest_idx = int(np.argmin(np.abs(pred_times - gt_t)))
        if abs(pred_times[nearest_idx] - gt_t) > tolerance_s:
            continue

        pred_row = pred_df.iloc[nearest_idx]
        entry: dict[str, float] = {"time_s": gt_t}
        for col in active_cols:
            gt_val = pd.to_numeric(gt_row[col], errors="coerce")
            pred_val = pd.to_numeric(pred_row[col], errors="coerce")
            if pd.notna(gt_val) and pd.notna(pred_val):
                entry[f"gt_{col}"] = float(gt_val)
                entry[f"pred_{col}"] = float(pred_val)
        aligned_rows.append(entry)

    aligned = pd.DataFrame(aligned_rows)
    if aligned.empty:
        raise ValueError("No timestamps matched within tolerance (check that GT rows are filled)")

    # Also compute total (customers + staff) when both are present
    eval_names = list(active_cols)
    if "customers" in active_cols and "staff" in active_cols:
        if all(
            c in aligned.columns for c in ("gt_customers", "gt_staff", "pred_customers", "pred_staff")
        ):
            aligned["gt_total"] = aligned["gt_customers"] + aligned["gt_staff"]
            aligned["pred_total"] = aligned["pred_customers"] + aligned["pred_staff"]
            eval_names.append("total")

    summaries: list[MetricSummary] = []
    for name in eval_names:
        gt_col, pred_col = f"gt_{name}", f"pred_{name}"
        if gt_col not in aligned.columns or pred_col not in aligned.columns:
            continue
        valid = aligned[["time_s", gt_col, pred_col]].dropna()
        if valid.empty:
            continue

        gt_vals = valid[gt_col].to_numpy(dtype=float)
        pred_vals = valid[pred_col].to_numpy(dtype=float)
        diffs = pred_vals - gt_vals
        abs_diffs = np.abs(diffs)

        worst_order = np.argsort(-abs_diffs)[:3]
        worst = tuple(
            (
                float(valid.iloc[i]["time_s"]),
                int(round(gt_vals[i])),
                int(round(pred_vals[i])),
            )
            for i in worst_order
            if abs_diffs[i] > 0
        )

        summaries.append(
            MetricSummary(
                metric=name,
                samples=len(valid),
                mae=round(float(np.mean(abs_diffs)), 2),
                bias=round(float(np.mean(diffs)), 2),
                max_error=int(round(float(np.max(abs_diffs)))),
                within_one_pct=round(float(np.mean(abs_diffs <= 1.0) * 100.0), 1),
                worst_timestamps=worst,
            )
        )

    return summaries


def format_report(summaries: list[MetricSummary]) -> str:
    header = f"{'Metric':<12} {'N':>4} {'MAE':>7} {'Bias':>7} {'MaxErr':>7} {'Within ±1':>10}"
    lines = [header, "-" * len(header)]
    for s in summaries:
        lines.append(
            f"{s.metric:<12} {s.samples:>4d} {s.mae:>7.2f} {s.bias:>+7.2f} "
            f"{s.max_error:>7d} {s.within_one_pct:>9.1f}%"
        )
    for s in summaries:
        if s.worst_timestamps:
            details = ", ".join(
                f"t={t:.1f}s (gt={gt}, pred={pr})" for t, gt, pr in s.worst_timestamps
            )
            lines.append(f"  Worst {s.metric}: {details}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground-truth template & accuracy evaluator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tpl = sub.add_parser("template", help="create a blank ground-truth CSV every N seconds")
    p_tpl.add_argument("--video", required=True, help="source video file")
    p_tpl.add_argument("--out", type=Path, required=True, help="output ground-truth CSV path")
    p_tpl.add_argument("--every", type=float, default=5.0, help="seconds between rows (default 5)")
    p_tpl.add_argument(
        "--snapshots", action="store_true", help="also save JPEG snapshots for easier counting"
    )

    p_cmp = sub.add_parser("compare", help="compare occupancy.csv against ground-truth CSV(s)")
    p_cmp.add_argument("--gt", type=Path, nargs="+", required=True, help="ground-truth CSV file(s)")
    p_cmp.add_argument(
        "--pred", type=Path, nargs="+", required=True, help="matching occupancy.csv file(s)"
    )
    p_cmp.add_argument("--tolerance", type=float, default=1.0, help="timestamp match tolerance (s)")
    p_cmp.add_argument(
        "--skip-warmup", type=float, default=2.0,
        help="ignore the first N seconds of each clip where TrackConfirmer is warming up (default 2.0; 0 to include all)",
    )

    args = parser.parse_args()

    if args.command == "template":
        rows = generate_template(
            args.video, args.out, every_seconds=args.every, save_snapshots=args.snapshots
        )
        print(f"Created template with {rows} rows: {args.out}")
        if args.snapshots:
            print(f"Snapshots saved in: {args.out.parent / f'{args.out.stem}_snapshots'}")
        return

    if len(args.gt) != len(args.pred):
        raise SystemExit("Error: pass the same number of --gt and --pred files")

    all_gt: list[pd.DataFrame] = []
    all_pred: list[pd.DataFrame] = []
    offset_s = 0.0
    for gt_path, pred_path in zip(args.gt, args.pred):
        gt_df = pd.read_csv(gt_path)
        pred_df = pd.read_csv(pred_path)
        if args.skip_warmup > 0:
            gt_df = gt_df[gt_df["time_s"] >= args.skip_warmup].reset_index(drop=True)
        if len(args.gt) > 1:
            print(f"\n=== {gt_path.name} ===")
            print(format_report(evaluate_frames(gt_df, pred_df, tolerance_s=args.tolerance)))
        gt_shifted = gt_df.copy()
        pred_shifted = pred_df.copy()
        gt_shifted["time_s"] = gt_shifted["time_s"] + offset_s
        pred_shifted["time_s"] = pred_shifted["time_s"] + offset_s
        all_gt.append(gt_shifted)
        all_pred.append(pred_shifted)
        offset_s += max(float(gt_df["time_s"].max()), float(pred_df["time_s"].max())) + 100.0

    combined_gt = pd.concat(all_gt, ignore_index=True)
    combined_pred = pd.concat(all_pred, ignore_index=True)
    if len(args.gt) > 1:
        print("\n=== OVERALL ===")
    print(format_report(evaluate_frames(combined_gt, combined_pred, tolerance_s=args.tolerance)))


if __name__ == "__main__":
    main()
