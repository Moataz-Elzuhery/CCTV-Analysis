import pandas as pd
import pytest

from tests.test_video_io import write_dummy_video
from tools.evaluate import evaluate_frames, format_report, generate_template


def test_generate_template_creates_rows_and_snapshots(tmp_path):
    video = tmp_path / "clip.mp4"
    write_dummy_video(video, frames=30, size=(64, 48))  # 10 FPS = 3 seconds
    out_csv = tmp_path / "eval" / "clip_gt.csv"

    rows = generate_template(str(video), out_csv, every_seconds=1.0, save_snapshots=True)

    assert rows == 3  # 0.0s, 1.0s, 2.0s
    df = pd.read_csv(out_csv)
    assert list(df["time_s"]) == [0.0, 1.0, 2.0]
    assert list(df.columns) == ["time_s", "customers", "staff"]
    snaps = list((tmp_path / "eval" / "clip_gt_snapshots").glob("*.jpg"))
    assert len(snaps) == 3


def test_evaluate_frames_computes_mae_bias_max_and_total():
    gt = pd.DataFrame(
        {
            "time_s": [0.0, 5.0, 10.0, 15.0],
            "customers": [4, 6, 5, 8],
            "staff": [2, 2, 3, 2],
        }
    )
    # Predictions: customers off by [+1, -1, 0, +2] -> MAE=1.0, Bias=+0.5, Max=2, Within±1=75%
    # staff exact match -> MAE=0.0, Bias=0.0, Max=0, Within±1=100%
    pred = pd.DataFrame(
        {
            "time_s": [0.0, 4.9, 10.1, 15.0],
            "customers": [5, 5, 5, 10],
            "staff": [2, 2, 3, 2],
        }
    )

    results = {s.metric: s for s in evaluate_frames(gt, pred, tolerance_s=0.5)}

    cust = results["customers"]
    assert cust.samples == 4
    assert cust.mae == 1.0
    assert cust.bias == 0.5
    assert cust.max_error == 2
    assert cust.within_one_pct == 75.0
    assert cust.worst_timestamps[0] == (15.0, 8, 10)

    staff = results["staff"]
    assert staff.mae == 0.0
    assert staff.bias == 0.0
    assert staff.within_one_pct == 100.0

    total = results["total"]
    assert total.mae == 1.0
    assert total.max_error == 2

    report = format_report(list(results.values()))
    assert "customers" in report and "staff" in report and "total" in report


def test_evaluate_frames_skips_blank_gt_rows():
    gt = pd.DataFrame({"time_s": [0.0, 5.0], "customers": [4, ""], "staff": [2, ""]})
    pred = pd.DataFrame({"time_s": [0.0, 5.0], "customers": [4, 9], "staff": [2, 9]})

    results = {s.metric: s for s in evaluate_frames(gt, pred)}
    assert results["customers"].samples == 1
    assert results["customers"].mae == 0.0


def test_evaluate_frames_skips_warmup_seconds():
    gt = pd.DataFrame({"time_s": [0.0, 5.0, 10.0], "customers": [8, 4, 5], "staff": [7, 2, 2]})
    pred = pd.DataFrame({"time_s": [0.0, 5.0, 10.0], "customers": [0, 4, 5], "staff": [0, 2, 2]})

    results = {s.metric: s for s in evaluate_frames(gt, pred, skip_warmup_s=2.0)}
    assert results["customers"].samples == 2
    assert results["customers"].mae == 0.0
    assert results["staff"].mae == 0.0


def test_evaluate_frames_rejects_missing_time_column():
    with pytest.raises(ValueError, match="time_s"):
        evaluate_frames(pd.DataFrame({"customers": [1]}), pd.DataFrame({"time_s": [0.0], "customers": [1]}))
