from src.schemas import BoundingBox, TrackedPerson
from src.track_filter import TrackConfirmer


def person(track_id: int) -> TrackedPerson:
    return TrackedPerson(track_id, BoundingBox(0, 0, 10, 10), 0.9)


def test_track_is_trusted_only_from_its_nth_frame():
    confirmer = TrackConfirmer(min_frames=3)
    passed = [len(confirmer.filter([person(1)], frame)) for frame in range(5)]
    assert passed == [0, 0, 1, 1, 1]


def test_flickering_ghost_never_passes():
    confirmer = TrackConfirmer(min_frames=5)
    ghost_frames = [0, 1, 2]  # appears for 3 frames, then vanishes
    results = [confirmer.filter([person(99)] if f in ghost_frames else [], f) for f in range(10)]
    assert all(result == [] for result in results)


def test_real_and_ghost_tracks_are_separated():
    confirmer = TrackConfirmer(min_frames=2)
    confirmer.filter([person(1), person(2)], 0)
    confirmed = confirmer.filter([person(1)], 1)  # 2 disappeared after one frame
    assert [p.track_id for p in confirmed] == [1]


def test_min_frames_of_zero_is_treated_as_one():
    assert len(TrackConfirmer(0).filter([person(1)], 0)) == 1
