import numpy as np

from src.schemas import BoundingBox, TrackedPerson
from src.staff_classifier import ModelStaffClassifier, UniformStaffClassifier, white_uniform_ratio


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
        staff_zone_confirm_frames=3,
    )

    # 1 frame behind counter: treated as staff while inside, NOT sticky yet if they step out
    behind_counter = TrackedPerson(31, BoundingBox(5, 20, 35, 80), 0.9)
    customers, staff = classifier.classify(dark_frame, [behind_counter], frame_index=0)
    assert customers == [] and [p.track_id for p in staff] == [31]
    stepped_out_early = TrackedPerson(31, BoundingBox(45, 20, 75, 80), 0.9)
    customers, staff = classifier.classify(dark_frame, [stepped_out_early], frame_index=1)
    assert [p.track_id for p in customers] == [31] and staff == []

    # 2 more frames behind counter (total 3) confirms sticky staff even in a dark suit
    classifier.classify(dark_frame, [behind_counter], frame_index=2)
    customers, staff = classifier.classify(dark_frame, [behind_counter], frame_index=3)
    assert customers == []
    assert [p.track_id for p in staff] == [31]

    # Steps out slightly -> now remains sticky as staff for the same track ID
    stepped_out = TrackedPerson(31, BoundingBox(45, 20, 75, 80), 0.9)
    customers, staff = classifier.classify(dark_frame, [stepped_out], frame_index=4)
    assert customers == []
    assert [p.track_id for p in staff] == [31]


class _FakeProbs:
    def __init__(self, p_customer: float, p_staff: float) -> None:
        self.data = np.array([p_customer, p_staff], dtype=np.float32)


class _FakeClsResult:
    def __init__(self, p_staff: float) -> None:
        self.probs = _FakeProbs(1.0 - p_staff, p_staff)


class _FakeClsModel:
    names = {0: "customer", 1: "staff"}

    def __init__(self, sequence: list[list[float]]) -> None:
        self._sequence = list(sequence)

    def predict(self, crops, imgsz=128, device="cpu", verbose=False):
        probs = self._sequence.pop(0)
        return [_FakeClsResult(p) for p in probs]


def test_model_staff_classifier_uses_per_track_voting():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    person = TrackedPerson(7, BoundingBox(20, 10, 80, 90), 0.9)

    # 3 strong staff predictions followed by 1 noisy customer prediction -> average still > 0.5
    fake_model = _FakeClsModel([[0.9], [0.85], [0.95], [0.1]])
    classifier = ModelStaffClassifier(model=fake_model, vote_window=5, threshold=0.5)

    for idx in range(4):
        customers, staff = classifier.classify(frame, [person], frame_index=idx)

    assert customers == []
    assert [p.track_id for p in staff] == [7]


def test_model_staff_classifier_applies_staff_zones_set_after_init():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    counter_zone = ((0.0, 20.0), (40.0, 20.0), (40.0, 95.0), (0.0, 95.0))
    fake_model = _FakeClsModel([[0.05], [0.05], [0.05], [0.05], [0.05]])
    classifier = ModelStaffClassifier(
        model=fake_model, vote_window=5, threshold=0.5, staff_zone_confirm_frames=3
    )
    classifier.set_staff_zones({"left_counter": counter_zone})

    behind_counter = TrackedPerson(31, BoundingBox(5, 20, 35, 80), 0.9)
    stepped_out = TrackedPerson(31, BoundingBox(45, 20, 75, 80), 0.9)

    # 1 frame inside -> not sticky yet when stepping out
    customers, staff = classifier.classify(frame, [behind_counter], frame_index=0)
    assert customers == [] and [p.track_id for p in staff] == [31]
    customers, staff = classifier.classify(frame, [stepped_out], frame_index=1)
    assert [p.track_id for p in customers] == [31] and staff == []

    # 2 more frames inside (total 3) confirms sticky staff
    classifier.classify(frame, [behind_counter], frame_index=2)
    customers, staff = classifier.classify(frame, [behind_counter], frame_index=3)
    assert customers == [] and [p.track_id for p in staff] == [31]

    # Now sticky even after stepping outside the counter zone
    customers, staff = classifier.classify(frame, [stepped_out], frame_index=4)
    assert customers == []
    assert [p.track_id for p in staff] == [31]
