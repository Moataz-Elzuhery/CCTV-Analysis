import numpy as np

from src.schemas import BoundingBox, TrackedPerson
from src.staff_classifier import UniformStaffClassifier, white_uniform_ratio


def _make_frame_with_person(color_bgr: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[10:90, 20:80] = color_bgr
    return frame


def test_white_uniform_person_is_classified_as_staff():
    frame = _make_frame_with_person((230, 230, 230))  # off-white uniform
    person = TrackedPerson(19, BoundingBox(20, 10, 80, 90), 0.9)

    assert white_uniform_ratio(frame, person.box) > 0.9
    classifier = UniformStaffClassifier(white_threshold=0.40)
    customers, staff = classifier.classify(frame, [person], frame_index=0)
    assert customers == []
    assert [p.track_id for p in staff] == [19]


def test_dark_clothed_person_is_classified_as_customer():
    frame = _make_frame_with_person((30, 30, 140))  # dark red/navy hoodie
    person = TrackedPerson(1, BoundingBox(20, 10, 80, 90), 0.9)

    classifier = UniformStaffClassifier(white_threshold=0.40)
    customers, staff = classifier.classify(frame, [person], frame_index=0)
    assert [p.track_id for p in customers] == [1]
    assert staff == []


def test_single_shadowed_frame_does_not_flip_confirmed_staff():
    white_frame = _make_frame_with_person((235, 235, 235))
    dark_frame = _make_frame_with_person((40, 40, 40))
    person = TrackedPerson(5, BoundingBox(20, 10, 80, 90), 0.9)

    classifier = UniformStaffClassifier(white_threshold=0.40, smoothing=0.25)
    for idx in range(5):
        classifier.classify(white_frame, [person], frame_index=idx)

    # One shadowed frame: smoothed score stays ~0.75 >= 0.40 -> still staff.
    customers, staff = classifier.classify(dark_frame, [person], frame_index=5)
    assert customers == []
    assert [p.track_id for p in staff] == [5]


def test_dark_suit_person_inside_staff_zone_is_marked_staff_and_sticky():
    dark_frame = _make_frame_with_person((20, 20, 20))  # black suit
    counter_zone = ((0.0, 20.0), (40.0, 20.0), (40.0, 95.0), (0.0, 95.0))
    classifier = UniformStaffClassifier(
        white_threshold=0.40,
        staff_zones={"left_counter": counter_zone},
    )

    # Standing behind counter -> marked as staff even in a dark suit
    behind_counter = TrackedPerson(31, BoundingBox(5, 20, 35, 80), 0.9)
    customers, staff = classifier.classify(dark_frame, [behind_counter], frame_index=0)
    assert customers == []
    assert [p.track_id for p in staff] == [31]

    # Steps out slightly -> remains sticky as staff for the same track ID
    stepped_out = TrackedPerson(31, BoundingBox(45, 20, 75, 80), 0.9)
    customers, staff = classifier.classify(dark_frame, [stepped_out], frame_index=1)
    assert customers == []
    assert [p.track_id for p in staff] == [31]
