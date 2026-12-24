"""Tests for HeatmapAccumulator and NoPurchaseTracker."""

import numpy as np

from src.conversion import NoPurchaseTracker
from src.heatmap import HeatmapAccumulator
from src.schemas import BoundingBox, TrackedPerson


def _person(track_id: int, x: float = 50.0, y: float = 50.0) -> TrackedPerson:
    return TrackedPerson(track_id, BoundingBox(x - 10, y - 30, x + 10, y), 0.9)


def test_heatmap_accumulates_renders_and_saves_png(tmp_path):
    hm = HeatmapAccumulator(frame_width=100, frame_height=100, grid_width=20, grid_height=20)
    empty = hm.render()
    assert empty.shape == (100, 100, 3)

    for _ in range(5):
        hm.update([_person(1, 50, 50)])
    assert hm.samples == 5

    bg = np.full((100, 100, 3), 40, dtype=np.uint8)
    blended = hm.render(background=bg)
    assert blended.shape == (100, 100, 3)
    assert not np.array_equal(blended, bg)

    out_png = tmp_path / "heatmap.png"
    hm.save(out_png, background=bg)
    assert out_png.is_file() and out_png.stat().st_size > 0


def test_no_purchase_tracker_separates_buyers_from_walkouts():
    tracker = NoPurchaseTracker(min_visit_s=5.0, checkout_min_s=2.0, exit_grace_s=3.0)

    # Track 1: in store 0..10s, at checkout 4..8s -> converted
    tracker.update(customers_in_store=[_person(1)], customers_at_checkout=[], time_s=0.0)
    tracker.update(customers_in_store=[_person(1)], customers_at_checkout=[_person(1)], time_s=4.0)
    tracker.update(customers_in_store=[_person(1)], customers_at_checkout=[_person(1)], time_s=7.0)
    tracker.update(customers_in_store=[_person(1)], customers_at_checkout=[], time_s=10.0)

    # Track 2: in store 0..8s, never visited checkout -> no_purchase
    tracker.update(customers_in_store=[_person(2)], customers_at_checkout=[], time_s=0.0)
    tracker.update(customers_in_store=[_person(2)], customers_at_checkout=[], time_s=8.0)

    # Track 3: brief 1s glance -> ignored
    tracker.update(customers_in_store=[_person(3)], customers_at_checkout=[], time_s=1.0)
    tracker.update(customers_in_store=[_person(3)], customers_at_checkout=[], time_s=2.0)

    tracker.flush()

    assert tracker.converted_visits == 1
    assert tracker.no_purchase_visits == 1
    assert tracker.total_visits == 2
    assert tracker.conversion_rate_pct == 50.0
