"""Track per-customer dwell / waiting time inside named zones (bounded RAM for 24/7).

A track's visit in a zone stays open while it is seen inside that zone and for
`exit_grace_s` seconds after it disappears (absorbing brief occlusions without
splitting one visit into two). Once expired—or when `flush()` is called at the
end of a run—visits lasting at least `min_dwell_s` seconds are emitted as
`DwellRecord`s and removed from memory.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import DwellRecord, TrackedPerson


@dataclass
class _ActiveVisit:
    entered_at: str
    exited_at: str
    enter_time_s: float
    exit_time_s: float
    counted: bool = False


class DwellTracker:
    """Tracks how long each customer (`track_id`) stays in each zone."""

    def __init__(
        self,
        *,
        exit_grace_s: float = 5.0,
        min_dwell_s: float = 5.0,
    ) -> None:
        self._exit_grace_s = max(0.0, exit_grace_s)
        self._min_dwell_s = max(0.0, min_dwell_s)
        # (zone, track_id) -> active visit
        self._active: dict[tuple[str, int], _ActiveVisit] = {}
        self._zone_totals: dict[str, int] = {}

        # Running summary stats (O(1) memory even on 24/7 streams)
        self.completed_visits: int = 0
        self.total_dwell_s: float = 0.0
        self.max_dwell_s: float = 0.0

    def zone_total(self, zone: str) -> int:
        """Cumulative confirmed visits (>= min_dwell_s) seen in `zone` so far."""
        return self._zone_totals.get(zone, 0)

    @property
    def avg_dwell_s(self) -> float:
        if self.completed_visits == 0:
            return 0.0
        return round(self.total_dwell_s / self.completed_visits, 2)

    def update(
        self,
        people_by_zone: dict[str, list[TrackedPerson]],
        time_s: float,
        timestamp: str,
    ) -> list[DwellRecord]:
        """Update active visits and return any visits that have now ended."""
        seen_keys: set[tuple[str, int]] = set()
        for zone, people in people_by_zone.items():
            for person in people:
                key = (zone, person.track_id)
                seen_keys.add(key)
                visit = self._active.get(key)
                if visit is None:
                    visit = _ActiveVisit(
                        entered_at=timestamp,
                        exited_at=timestamp,
                        enter_time_s=time_s,
                        exit_time_s=time_s,
                    )
                    self._active[key] = visit
                else:
                    visit.exited_at = timestamp
                    visit.exit_time_s = time_s

                # Mark visit as confirmed live once elapsed time reaches min_dwell_s (avoid double counting).
                if not visit.counted and (visit.exit_time_s - visit.enter_time_s) >= self._min_dwell_s:
                    visit.counted = True
                    self._zone_totals[zone] = self._zone_totals.get(zone, 0) + 1

        expired_keys = [
            key
            for key, visit in self._active.items()
            if key not in seen_keys and (time_s - visit.exit_time_s) > self._exit_grace_s
        ]
        return self._close_keys(expired_keys)

    def flush(self) -> list[DwellRecord]:
        """Close all still-active visits (call at end of video / shutdown)."""
        return self._close_keys(list(self._active.keys()))

    def _close_keys(self, keys: list[tuple[str, int]]) -> list[DwellRecord]:
        """Remove the given active visits, emit those lasting >= min_dwell_s, and update stats."""
        completed: list[DwellRecord] = []
        for key in keys:
            visit = self._active.pop(key)
            duration_s = round(max(0.0, visit.exit_time_s - visit.enter_time_s), 2)
            if duration_s < self._min_dwell_s:
                continue
            zone, track_id = key
            record = DwellRecord(
                zone=zone,
                track_id=track_id,
                entered_at=visit.entered_at,
                exited_at=visit.exited_at,
                enter_time_s=round(visit.enter_time_s, 2),
                exit_time_s=round(visit.exit_time_s, 2),
                duration_s=duration_s,
            )
            completed.append(record)
            self.completed_visits += 1
            self.total_dwell_s += duration_s
            if duration_s > self.max_dwell_s:
                self.max_dwell_s = duration_s
        return completed
