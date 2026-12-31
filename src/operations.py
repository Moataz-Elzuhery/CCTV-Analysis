"""Rule-based operational monitoring (cashier absence & queue congestion).

Pure, zero-model, bounded-memory logic that turns live staff/queue counts into
actionable `OperationalIssue` records tagged with the responsible department:
  * `cashier_absent`            -> department="operations",       severity="warning"
  * `cashier_absent_with_queue` -> department="customer_service", severity="critical"
  * `queue_congestion`          -> department="customer_service", severity="warning"|"critical"
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from src.schemas import OperationalIssue, Point, TrackedPerson
from src.zones import point_in_polygon


def is_within_business_hours(
    timestamp: str,
    business_hours: tuple[int, int] | None,
) -> bool:
    """Return True if `timestamp` falls inside `[open_hour, close_hour)` (supports overnight)."""
    if business_hours is None or not timestamp:
        return True
    try:
        hour = datetime.fromisoformat(timestamp).hour
    except ValueError:
        return True
    open_hour, close_hour = business_hours
    if open_hour == close_hour:
        return True
    if open_hour < close_hour:
        return open_hour <= hour < close_hour
    # Overnight schedule (e.g. 9 -> 2 means 09:00 through 01:59 next day).
    return hour >= open_hour or hour < close_hour


@dataclass
class _OpenSpan:
    started_at: str
    last_at: str
    start_time_s: float
    last_time_s: float
    peak_queue: int = 0


class OperationsMonitor:
    """Monitors cashier station coverage and cashier queue congestion."""

    def __init__(
        self,
        *,
        cashier_zone: tuple[Point, ...] | None = None,
        cashier_absent_after_s: float = 30.0,
        queue_alert_threshold: int = 4,
        queue_alert_after_s: float = 20.0,
        business_hours: tuple[int, int] | None = None,
    ) -> None:
        if business_hours is not None:
            open_hour, close_hour = business_hours
            valid_open = isinstance(open_hour, int) and not isinstance(open_hour, bool) and 0 <= open_hour <= 23
            valid_close = isinstance(close_hour, int) and not isinstance(close_hour, bool) and 0 <= close_hour <= 23
            if not (valid_open and valid_close):
                raise ValueError(
                    f"business_hours must be two integers in 0..23; got {business_hours!r}"
                )
        self._cashier_zone = cashier_zone
        self._cashier_absent_after_s = max(0.0, cashier_absent_after_s)
        self._queue_alert_threshold = max(1, queue_alert_threshold)
        self._queue_alert_after_s = max(0.0, queue_alert_after_s)
        self._business_hours = business_hours

        self._absence_span: _OpenSpan | None = None
        self._queue_span: _OpenSpan | None = None

        self.cashier_absence_count: int = 0
        self.queue_congestion_count: int = 0

    def update(
        self,
        *,
        staff: list[TrackedPerson],
        queue_count: int,
        time_s: float,
        timestamp: str,
    ) -> list[OperationalIssue]:
        """Evaluate cashier coverage and queue length for the current frame."""
        issues: list[OperationalIssue] = []

        if self._cashier_zone is not None:
            if not is_within_business_hours(timestamp, self._business_hours):
                # Close any open absence span at closing time and stay quiet while closed.
                issue = self._close_absence()
                if issue is not None:
                    issues.append(issue)
            else:
                cashier_present = any(
                    point_in_polygon(staff_member.box.bottom_center, self._cashier_zone)
                    for staff_member in staff
                )
                if not cashier_present:
                    if self._absence_span is None:
                        self._absence_span = _OpenSpan(
                            started_at=timestamp,
                            last_at=timestamp,
                            start_time_s=time_s,
                            last_time_s=time_s,
                            peak_queue=queue_count,
                        )
                    else:
                        self._absence_span.last_at = timestamp
                        self._absence_span.last_time_s = time_s
                        if queue_count > self._absence_span.peak_queue:
                            self._absence_span.peak_queue = queue_count
                else:
                    issue = self._close_absence()
                    if issue is not None:
                        issues.append(issue)

        if queue_count >= self._queue_alert_threshold:
            if self._queue_span is None:
                self._queue_span = _OpenSpan(
                    started_at=timestamp,
                    last_at=timestamp,
                    start_time_s=time_s,
                    last_time_s=time_s,
                    peak_queue=queue_count,
                )
            else:
                self._queue_span.last_at = timestamp
                self._queue_span.last_time_s = time_s
                if queue_count > self._queue_span.peak_queue:
                    self._queue_span.peak_queue = queue_count
        else:
            issue = self._close_queue()
            if issue is not None:
                issues.append(issue)

        return issues

    def flush(self) -> list[OperationalIssue]:
        """Close any still-open spans at end of video / shutdown."""
        issues: list[OperationalIssue] = []
        absence = self._close_absence()
        if absence is not None:
            issues.append(absence)
        queue = self._close_queue()
        if queue is not None:
            issues.append(queue)
        return issues

    def _close_absence(self) -> OperationalIssue | None:
        """Close the cashier-absence span, escalating to `cashier_absent_with_queue` if `peak_queue > 0`."""
        span = self._absence_span
        self._absence_span = None
        if span is None:
            return None
        duration_s = round(max(0.0, span.last_time_s - span.start_time_s), 2)
        if duration_s < self._cashier_absent_after_s:
            return None
        self.cashier_absence_count += 1
        if span.peak_queue > 0:
            return OperationalIssue(
                issue_type="cashier_absent_with_queue",
                department="customer_service",
                severity="critical",
                started_at=span.started_at,
                ended_at=span.last_at,
                duration_s=duration_s,
                details=f"Cashier absent for {duration_s:.1f}s while {span.peak_queue} customer(s) waited",
            )
        return OperationalIssue(
            issue_type="cashier_absent",
            department="operations",
            severity="warning",
            started_at=span.started_at,
            ended_at=span.last_at,
            duration_s=duration_s,
            details=f"Cashier absent from counter for {duration_s:.1f}s",
        )

    def _close_queue(self) -> OperationalIssue | None:
        """Close the queue-congestion span, marking severity `critical` when peak >= 2 * threshold."""
        span = self._queue_span
        self._queue_span = None
        if span is None:
            return None
        duration_s = round(max(0.0, span.last_time_s - span.start_time_s), 2)
        if duration_s < self._queue_alert_after_s:
            return None
        self.queue_congestion_count += 1
        severity = "critical" if span.peak_queue >= self._queue_alert_threshold * 2 else "warning"
        return OperationalIssue(
            issue_type="queue_congestion",
            department="customer_service",
            severity=severity,
            started_at=span.started_at,
            ended_at=span.last_at,
            duration_s=duration_s,
            details=f"Queue congestion for {duration_s:.1f}s (peak={span.peak_queue})",
        )
