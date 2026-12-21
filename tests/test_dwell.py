"""Unit tests for DwellTracker (customer dwell & queue waiting time)."""

from src.dwell import DwellTracker
from src.schemas import BoundingBox, TrackedPerson


def _person(track_id: int) -> TrackedPerson:
    return TrackedPerson(track_id, BoundingBox(0, 0, 10, 20), 0.9)


def test_dwell_tracker_absorbs_brief_occlusion_and_emits_after_grace():
    tracker = DwellTracker(exit_grace_s=2.0, min_dwell_s=1.0)

    # Person 1 present from t=0 to t=5, briefly occluded at t=2 (<= 2s grace)
    assert tracker.update({"customers": [_person(1)]}, 0.0, "2026-12-21T10:00:00+02:00") == []
    assert tracker.update({"customers": []}, 2.0, "2026-12-21T10:00:02+02:00") == []
    assert tracker.update({"customers": [_person(1)]}, 5.0, "2026-12-21T10:00:05+02:00") == []

    # Missing for 2.0s (still within grace) -> not closed yet
    assert tracker.update({"customers": []}, 7.0, "2026-12-21T10:00:07+02:00") == []

    # Missing for > 2.0s -> closed with duration 5.0s (exit_time_s is last seen = 5.0)
    records = tracker.update({"customers": []}, 7.1, "2026-12-21T10:00:07.100+02:00")
    assert len(records) == 1
    assert records[0].zone == "customers"
    assert records[0].track_id == 1
    assert records[0].duration_s == 5.0
    assert tracker.completed_visits == 1
    assert tracker.avg_dwell_s == 5.0
    assert tracker.max_dwell_s == 5.0


def test_dwell_tracker_ignores_short_glances_and_flushes_active():
    tracker = DwellTracker(exit_grace_s=1.0, min_dwell_s=2.0)

    # Person 1 stays 0.5s (below min_dwell_s=2.0) -> ignored
    tracker.update({"queue": [_person(1)]}, 0.0, "2026-12-21T10:00:00+02:00")
    tracker.update({"queue": [_person(1)]}, 0.5, "2026-12-21T10:00:00.500+02:00")
    assert tracker.update({"queue": []}, 2.0, "2026-12-21T10:00:02+02:00") == []

    # Person 2 stays 4.0s and is still present at shutdown -> emitted by flush()
    tracker.update({"queue": [_person(2)]}, 3.0, "2026-12-21T10:00:03+02:00")
    tracker.update({"queue": [_person(2)]}, 7.0, "2026-12-21T10:00:07+02:00")
    flushed = tracker.flush()
    assert len(flushed) == 1
    assert flushed[0].track_id == 2
    assert flushed[0].zone == "queue"
    assert flushed[0].duration_s == 4.0
    assert tracker.flush() == []  # bounded memory: active dict is now empty


def test_dwell_tracker_counts_zone_total_live_without_double_counting():
    tracker = DwellTracker(exit_grace_s=2.0, min_dwell_s=1.0)

    tracker.update({"customers": [_person(1)]}, 0.0, "2026-12-21T10:00:00+02:00")
    assert tracker.zone_total("customers") == 0  # not yet 1.0s

    tracker.update({"customers": [_person(1)]}, 1.0, "2026-12-21T10:00:01+02:00")
    assert tracker.zone_total("customers") == 1  # counted live while still inside

    tracker.update({"customers": [_person(1), _person(2)]}, 2.0, "2026-12-21T10:00:02+02:00")
    assert tracker.zone_total("customers") == 1  # person 1 not double-counted; person 2 just arrived

    tracker.update({"customers": [_person(1), _person(2)]}, 3.0, "2026-12-21T10:00:03+02:00")
    assert tracker.zone_total("customers") == 2
