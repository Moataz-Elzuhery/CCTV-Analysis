"""
Unit tests for PPEChecker (gloves, mask, hair_cover food-safety compliance).
PPE اختصار لـ Personal Protective Equipment — بالعربي: معدات الحماية والوقاية الشخصية (زي القفازات والكمامة وغطاء الشعر).
"""

import numpy as np

from src.ppe_checker import PPEChecker
from src.schemas import BoundingBox, TrackedPerson


class _FakeTensor:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self._values)


class _FakeBoxes:
    def __init__(self, cls_ids: list[int]) -> None:
        self.cls = _FakeTensor(cls_ids)


class _FakeResult:
    def __init__(self, cls_ids: list[int]) -> None:
        self.boxes = _FakeBoxes(cls_ids)


class _FakePPEModel:
    names = {0: "gloves", 1: "mask", 2: "hair_cover", 3: "no_mask"}

    def __init__(self, seq: list[list[int]]) -> None:
        self._seq = list(seq)

    def predict(self, crops, conf=0.35, imgsz=320, device="cpu", verbose=False):
        cls_ids = self._seq.pop(0)
        return [_FakeResult(cls_ids) for _ in crops]


def _staff() -> TrackedPerson:
    return TrackedPerson(4, BoundingBox(10, 10, 60, 90), 0.9, role="staff")


def test_ppe_full_compliance_emits_no_issues():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        model=_FakePPEModel([[0, 1, 2], [0, 1, 2]]),
        violation_after_s=10.0,
    )
    assert checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-24T10:00:00+02:00") == []
    assert checker.check(frame, [_staff()], time_s=15.0, timestamp="2026-12-24T10:00:15+02:00") == []
    assert checker.flush() == []
    assert checker.compliance_rate_pct == 100.0
    assert checker.violation_count == 0


def test_ppe_missing_gloves_emits_critical_food_safety_issue():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Frames: missing gloves (0) at t=0, t=12 -> resolved at t=13 (all items present)
    checker = PPEChecker(
        model=_FakePPEModel([[1, 2], [1, 2], [0, 1, 2]]),
        violation_after_s=10.0,
    )
    assert checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-24T10:00:00+02:00") == []
    assert checker.check(frame, [_staff()], time_s=12.0, timestamp="2026-12-24T10:00:12+02:00") == []
    issues = checker.check(frame, [_staff()], time_s=13.0, timestamp="2026-12-24T10:00:13+02:00")

    assert len(issues) == 1
    assert issues[0].issue_type == "ppe_violation"
    assert issues[0].department == "food_safety"
    assert issues[0].severity == "critical"
    assert "gloves" in issues[0].details
    assert issues[0].duration_s == 12.0
    assert checker.compliance_rate_pct == 33.3
    assert checker.violation_count == 1


def test_ppe_explicit_negative_no_mask_emits_on_flush():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Explicit negative class `no_mask` (3) with gloves and hair_cover present
    checker = PPEChecker(
        model=_FakePPEModel([[0, 2, 3], [0, 2, 3]]),
        violation_after_s=5.0,
    )
    checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-24T11:00:00+02:00")
    checker.check(frame, [_staff()], time_s=8.0, timestamp="2026-12-24T11:00:08+02:00")
    flushed = checker.flush()

    assert len(flushed) == 1
    assert flushed[0].department == "food_safety"
    assert flushed[0].severity == "critical"
    assert "mask" in flushed[0].details


def test_ppe_occlusion_within_grace_does_not_flag_staff():
    """Once seen wearing all items, brief hiding by body/angle within `seen_grace_s` stays compliant."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        # t=0: all 3 seen | t=5 & t=18: mask hidden | t=19: mask visible again
        model=_FakePPEModel([[0, 1, 2], [0, 2], [0, 2], [0, 1, 2]]),
        violation_after_s=10.0,
        seen_grace_s=20.0,
    )
    assert checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-28T10:00:00+02:00") == []
    assert checker.check(frame, [_staff()], time_s=5.0, timestamp="2026-12-28T10:00:05+02:00") == []
    assert checker.last_statuses[4].missing_items == ()
    assert checker.check(frame, [_staff()], time_s=18.0, timestamp="2026-12-28T10:00:18+02:00") == []
    assert checker.last_statuses[4].missing_items == ()
    assert checker.check(frame, [_staff()], time_s=19.0, timestamp="2026-12-28T10:00:19+02:00") == []
    assert checker.flush() == []
    assert checker.compliance_rate_pct == 100.0
    assert checker.violation_count == 0


def test_ppe_occlusion_past_grace_triggers_confirmed_violation():
    """If an item stays unseen past `seen_grace_s` AND `violation_after_s`, it turns red and emits."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        # t=0: all 3 seen | t=21 (> grace 20s): start span | t=32 (11s missing): confirm red
        model=_FakePPEModel([[0, 1, 2], [0, 2], [0, 2]]),
        violation_after_s=10.0,
        seen_grace_s=20.0,
    )
    checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-28T10:00:00+02:00")
    checker.check(frame, [_staff()], time_s=21.0, timestamp="2026-12-28T10:00:21+02:00")
    assert checker.last_statuses[4].missing_items == ()  # not yet debounced
    checker.check(frame, [_staff()], time_s=32.0, timestamp="2026-12-28T10:00:32+02:00")
    assert checker.last_statuses[4].missing_items == ("mask",)
    issues = checker.flush()
    assert len(issues) == 1
    assert "mask" in issues[0].details


def test_ppe_no_instant_red_overlay_before_violation_after_s():
    """Never flash a red box on frame 1; only after missing continuously for `violation_after_s`."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        model=_FakePPEModel([[1, 2], [1, 2], [1, 2]]),
        violation_after_s=10.0,
        seen_grace_s=20.0,
    )
    checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-28T10:00:00+02:00")
    assert checker.last_statuses[4].missing_items == ()
    checker.check(frame, [_staff()], time_s=5.0, timestamp="2026-12-28T10:00:05+02:00")
    assert checker.last_statuses[4].missing_items == ()
    checker.check(frame, [_staff()], time_s=11.0, timestamp="2026-12-28T10:00:11+02:00")
    assert checker.last_statuses[4].missing_items == ("gloves",)


def test_ppe_explicit_negative_overrides_occlusion_grace():
    """Explicit `no_mask` clears occlusion memory immediately instead of waiting for `seen_grace_s`."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        # t=0: wearing mask | t=2 & t=8: explicit `no_mask` (3)
        model=_FakePPEModel([[0, 1, 2], [0, 2, 3], [0, 2, 3]]),
        violation_after_s=5.0,
        seen_grace_s=20.0,
    )
    checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-28T10:00:00+02:00")
    checker.check(frame, [_staff()], time_s=2.0, timestamp="2026-12-28T10:00:02+02:00")
    assert checker.last_statuses[4].missing_items == ()
    checker.check(frame, [_staff()], time_s=8.0, timestamp="2026-12-28T10:00:08+02:00")
    assert checker.last_statuses[4].missing_items == ("mask",)
    issues = checker.flush()
    assert len(issues) == 1
    assert "mask" in issues[0].details


def test_ppe_closes_open_violation_when_staff_leaves_frame():
    """When the last staff member exits the frame, any open violation closes immediately."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    checker = PPEChecker(
        model=_FakePPEModel([[1, 2], [1, 2]]),
        violation_after_s=10.0,
        seen_grace_s=20.0,
    )
    assert checker.check(frame, [_staff()], time_s=0.0, timestamp="2026-12-31T01:00:00+02:00") == []
    assert checker.check(frame, [_staff()], time_s=12.0, timestamp="2026-12-31T01:00:12+02:00") == []
    issues = checker.check(frame, [], time_s=13.0, timestamp="2026-12-31T01:00:13+02:00")

    assert len(issues) == 1
    assert issues[0].issue_type == "ppe_violation"
    assert "gloves" in issues[0].details
    assert issues[0].duration_s == 12.0
    assert checker.flush() == []
