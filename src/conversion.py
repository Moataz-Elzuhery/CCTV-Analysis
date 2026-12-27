"""Estimate no-purchase (walk-out) vs. checkout-converted customer visits.

A confirmed customer visit in the `customers` zone is counted as:
  * **converted**   if the customer spent at least `checkout_min_s` seconds inside
                    the `queue` / checkout zone during their visit.
  * **no_purchase** if their visit lasted at least `min_visit_s` seconds and ended
                    without spending enough time at checkout.

Note: like all track-based metrics inside a crowded aisle, treat this as an
estimate (best paired with a door camera and a well-placed `queue` zone).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import TrackedPerson


@dataclass
class _VisitState:
    first_time_s: float
    last_time_s: float
    checkout_first_s: float | None = None
    checkout_total_s: float = 0.0
    checkout_last_s: float | None = None
    visited_checkout: bool = False


class NoPurchaseTracker:
    """Bounded-memory tracker comparing total shop visits against checkout visits."""

    def __init__(
        self,
        *,
        min_visit_s: float = 5.0,
        checkout_min_s: float = 2.0,
        exit_grace_s: float = 5.0,
    ) -> None:
        self._min_visit_s = max(0.0, min_visit_s)
        self._checkout_min_s = max(0.0, checkout_min_s)
        self._exit_grace_s = max(0.0, exit_grace_s)
        self._active: dict[int, _VisitState] = {}

        self.converted_visits: int = 0
        self.no_purchase_visits: int = 0

    @property
    def total_visits(self) -> int:
        return self.converted_visits + self.no_purchase_visits

    @property
    def conversion_rate_pct(self) -> float:
        total = self.total_visits
        if total == 0:
            return 0.0
        return round((self.converted_visits / total) * 100.0, 1)

    def update(
        self,
        *,
        customers_in_store: list[TrackedPerson],
        customers_at_checkout: list[TrackedPerson],
        time_s: float,
    ) -> None:
        store_track_ids = {person.track_id for person in customers_in_store}
        checkout_track_ids = {person.track_id for person in customers_at_checkout}

        for track_id in store_track_ids | checkout_track_ids:
            visit_state = self._active.get(track_id)
            if visit_state is None:
                visit_state = _VisitState(first_time_s=time_s, last_time_s=time_s)
                self._active[track_id] = visit_state
            else:
                visit_state.last_time_s = time_s

            if track_id in checkout_track_ids:
                if visit_state.checkout_last_s is not None:
                    elapsed_seconds = max(0.0, time_s - visit_state.checkout_last_s)
                    if elapsed_seconds <= self._exit_grace_s:
                        visit_state.checkout_total_s += elapsed_seconds
                visit_state.checkout_last_s = time_s
                if visit_state.checkout_first_s is None:
                    visit_state.checkout_first_s = time_s
                if visit_state.checkout_total_s >= self._checkout_min_s:
                    visit_state.visited_checkout = True

        expired_track_ids = [
            track_id
            for track_id, visit_state in self._active.items()
            if track_id not in store_track_ids
            and track_id not in checkout_track_ids
            and (time_s - visit_state.last_time_s) > self._exit_grace_s
        ]
        self._close(expired_track_ids)

    def flush(self) -> None:
        self._close(list(self._active.keys()))

    def _close(self, track_ids: list[int]) -> None:
        for track_id in track_ids:
            visit_state = self._active.pop(track_id)
            duration_seconds = visit_state.last_time_s - visit_state.first_time_s
            if duration_seconds < self._min_visit_s:
                continue
            if visit_state.visited_checkout:
                self.converted_visits += 1
            else:
                self.no_purchase_visits += 1
