"""Suppress short-lived "ghost" tracks before they reach the counters."""

from __future__ import annotations

from src.config import STALE_TRACK_FRAMES
from src.schemas import TrackedPerson


class TrackConfirmer:
    """Lets a track through only after it has appeared in `min_frames` frames.

    Flickering false detections (a reflection, a half-hidden person) last a frame
    or two but still receive a track ID, which inflates the ID count and can
    trigger false line crossings. Requiring a minimum lifetime removes most of them.

    Keep ONE instance per video/stream (it remembers each ID across frames).
    """

    def __init__(self, min_frames: int) -> None:
        self._min_frames = max(1, min_frames)
        self._frames_seen: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}

    def filter(self, people: list[TrackedPerson], frame_index: int) -> list[TrackedPerson]:
        for person in people:
            track_id = person.track_id
            self._frames_seen[track_id] = self._frames_seen.get(track_id, 0) + 1
            self._last_seen[track_id] = frame_index

        confirmed = [
            person for person in people if self._frames_seen[person.track_id] >= self._min_frames
        ]
        self._forget_stale(frame_index)
        return confirmed

    def _forget_stale(self, frame_index: int) -> None:
        cutoff = frame_index - STALE_TRACK_FRAMES
        stale_track_ids = [
            track_id for track_id, last_seen_frame in self._last_seen.items()
            if last_seen_frame < cutoff
        ]
        for track_id in stale_track_ids:
            del self._last_seen[track_id]
            self._frames_seen.pop(track_id, None)
