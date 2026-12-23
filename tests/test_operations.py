"""Unit tests for OperationsMonitor (cashier absence & queue congestion rules)."""

from src.operations import OperationsMonitor
from src.schemas import BoundingBox, TrackedPerson

CASHIER_ZONE = ((0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0))


def _staff_at(x: float, y: float) -> TrackedPerson:
    return TrackedPerson(1, BoundingBox(x - 5, y - 20, x + 5, y), 0.9, role="staff")


def test_cashier_absent_emits_operations_warning_and_upgrades_when_queue_waits():
    mon = OperationsMonitor(cashier_zone=CASHIER_ZONE, cashier_absent_after_s=10.0)

    # Brief 5s absence -> ignored
    assert mon.update(staff=[], queue_count=0, time_s=0.0, timestamp="2026-12-24T10:00:00+02:00") == []
    assert mon.update(staff=[], queue_count=0, time_s=5.0, timestamp="2026-12-24T10:00:05+02:00") == []
    assert mon.update(staff=[_staff_at(20, 25)], queue_count=0, time_s=6.0, timestamp="2026-12-24T10:00:06+02:00") == []

    # 15s absence with no queue -> warning for operations
    mon.update(staff=[], queue_count=0, time_s=10.0, timestamp="2026-12-24T10:00:10+02:00")
    mon.update(staff=[], queue_count=0, time_s=25.0, timestamp="2026-12-24T10:00:25+02:00")
    issues = mon.update(staff=[_staff_at(20, 25)], queue_count=0, time_s=26.0, timestamp="2026-12-24T10:00:26+02:00")
    assert len(issues) == 1
    assert issues[0].issue_type == "cashier_absent"
    assert issues[0].department == "operations"
    assert issues[0].severity == "warning"
    assert issues[0].duration_s == 15.0

    # 12s absence WITH queue waiting -> critical for customer_service on flush()
    mon.update(staff=[], queue_count=3, time_s=40.0, timestamp="2026-12-24T10:00:40+02:00")
    mon.update(staff=[], queue_count=4, time_s=52.0, timestamp="2026-12-24T10:00:52+02:00")
    flushed = mon.flush()
    assert len(flushed) == 1
    assert flushed[0].issue_type == "cashier_absent_with_queue"
    assert flushed[0].department == "customer_service"
    assert flushed[0].severity == "critical"
    assert mon.cashier_absence_count == 2


def test_queue_congestion_emits_customer_service_issue():
    mon = OperationsMonitor(queue_alert_threshold=3, queue_alert_after_s=10.0)

    mon.update(staff=[], queue_count=3, time_s=0.0, timestamp="2026-12-24T11:00:00+02:00")
    mon.update(staff=[], queue_count=6, time_s=15.0, timestamp="2026-12-24T11:00:15+02:00")
    issues = mon.update(staff=[], queue_count=1, time_s=16.0, timestamp="2026-12-24T11:00:16+02:00")

    assert len(issues) == 1
    assert issues[0].issue_type == "queue_congestion"
    assert issues[0].department == "customer_service"
    assert issues[0].severity == "critical"  # peak=6 >= 2 * threshold(3)
    assert issues[0].duration_s == 15.0
    assert mon.queue_congestion_count == 1
