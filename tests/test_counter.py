import pytest

from src.counter import LineCounter
from src.schemas import BoundingBox, Direction, TrackedPerson

# Horizontal line at y=100 spanning x=0..200. Moving DOWN the frame = ENTRY.
LINE_START, LINE_END = (0.0, 100.0), (200.0, 100.0)


def person_with_feet_at(x: float, y: float, track_id: int = 1) -> TrackedPerson:
    return TrackedPerson(track_id, BoundingBox(x - 10, y - 80, x + 10, y), 0.9)


def make_counter() -> LineCounter:
    return LineCounter(LINE_START, LINE_END, margin_px=5)


def feed(counter: LineCounter, ys: list[float], track_id: int = 1):
    events = []
    for frame_index, y in enumerate(ys):
        events += counter.update([person_with_feet_at(100, y, track_id)], frame_index)
    return events


def test_moving_down_across_line_is_an_entry():
    counter = make_counter()
    events = feed(counter, [60, 80, 120, 140])
    assert [e.direction for e in events] == [Direction.ENTRY]
    assert (counter.entries, counter.exits) == (1, 0)


def test_moving_up_across_line_is_an_exit():
    counter = make_counter()
    events = feed(counter, [140, 120, 80, 60])
    assert [e.direction for e in events] == [Direction.EXIT]
    assert (counter.entries, counter.exits) == (0, 1)


def test_standing_still_never_counts():
    counter = make_counter()
    assert feed(counter, [60] * 20) == []


def test_person_who_never_reaches_the_line_is_not_counted():
    counter = make_counter()
    assert feed(counter, [30, 50, 70, 50, 30]) == []


def test_jitter_inside_dead_band_is_ignored():
    counter = make_counter()
    # Starts above, wobbles within +-5px of the line, never clearly crosses.
    assert feed(counter, [60, 98, 103, 99, 102, 97]) == []


def test_each_person_is_counted_independently():
    counter = make_counter()
    # Person 1 walks down (crosses once). Person 2 walks up (crosses once).
    paths = [(60, 140), (140, 60), (120, 80)]  # (y of person 1, y of person 2)
    for frame_index, (y1, y2) in enumerate(paths):
        counter.update(
            [person_with_feet_at(50, y1, track_id=1), person_with_feet_at(150, y2, track_id=2)],
            frame_index,
        )
    assert (counter.entries, counter.exits) == (1, 1)


def test_zero_length_line_is_rejected():
    with pytest.raises(ValueError):
        LineCounter((10, 10), (10, 10))
