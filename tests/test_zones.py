import pytest

from src.schemas import BoundingBox, TrackedPerson
from src.zones import ZoneCounter, point_in_polygon

SQUARE = ((10.0, 10.0), (110.0, 10.0), (110.0, 110.0), (10.0, 110.0))


def person_with_feet_at(x: float, y: float, track_id: int = 1) -> TrackedPerson:
    return TrackedPerson(track_id, BoundingBox(x - 10, y - 60, x + 10, y), 0.9)


def test_point_in_polygon_inside_and_outside():
    assert point_in_polygon((50.0, 50.0), SQUARE) is True
    assert point_in_polygon((5.0, 50.0), SQUARE) is False
    assert point_in_polygon((120.0, 120.0), SQUARE) is False


def test_zone_counter_tracks_live_count_peak_and_events():
    counter = ZoneCounter({"customers": SQUARE})

    # Frame 0: one person inside, one outside
    u0 = counter.update(
        [person_with_feet_at(50, 50, track_id=1), person_with_feet_at(5, 5, track_id=2)],
        frame_index=0,
    )
    assert counter.current_counts == {"customers": 1}
    assert counter.peak_counts == {"customers": 1}
    assert [p.track_id for p in u0.people_by_zone["customers"]] == [1]
    assert [(e.frame_index, e.zone, e.count) for e in u0.events] == [(0, "customers", 1)]

    # Frame 1: same count -> no duplicate event
    u1 = counter.update([person_with_feet_at(60, 60, track_id=1)], frame_index=1)
    assert u1.events == []

    # Frame 2: two people inside -> peak rises to 2
    u2 = counter.update(
        [person_with_feet_at(50, 50, track_id=1), person_with_feet_at(80, 80, track_id=3)],
        frame_index=2,
    )
    assert counter.current_counts == {"customers": 2}
    assert counter.peak_counts == {"customers": 2}
    assert [(e.frame_index, e.zone, e.count) for e in u2.events] == [(2, "customers", 2)]

    # Frame 3: everyone leaves -> current drops to 0, peak stays 2
    u3 = counter.update([], frame_index=3)
    assert counter.current_counts == {"customers": 0}
    assert counter.peak_counts == {"customers": 2}
    assert [(e.frame_index, e.zone, e.count) for e in u3.events] == [(3, "customers", 0)]
    assert counter.unique_track_ids == {"customers": {1, 3}}


def test_id_switch_does_not_inflate_live_or_peak_count():
    counter = ZoneCounter({"customers": SQUARE})
    counter.update([person_with_feet_at(50, 50, track_id=10)], frame_index=0)
    counter.update([person_with_feet_at(52, 50, track_id=76)], frame_index=1)
    assert counter.current_counts == {"customers": 1}
    assert counter.peak_counts == {"customers": 1}


def test_invalid_zones_are_rejected():
    with pytest.raises(ValueError):
        ZoneCounter({})
    with pytest.raises(ValueError):
        ZoneCounter({"bad": ((0.0, 0.0), (10.0, 10.0))})
