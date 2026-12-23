"""Per-track staff vote (V9-hos design 5.3)."""
import pytest

from staff_vote import StaffVote


def decided(v, probs, subject="a"):
    t = 0.0
    for p in probs:
        assert v.want_crop(subject, t, 120)
        v.add(subject, t, p)
        t += 1.0
    return t


def test_unknown_until_three():
    v = StaffVote()
    decided(v, [0.9, 0.9])
    assert v.role("a") == ("unknown", None)


def test_staff_mean():
    v = StaffVote()
    decided(v, [0.9, 0.8, 0.7])
    role, conf = v.role("a")
    assert role == "staff" and conf == pytest.approx(0.8)


def test_non_staff_confidence():
    v = StaffVote()
    decided(v, [0.1, 0.2, 0.3])
    role, conf = v.role("a")
    assert role == "non_staff" and conf == pytest.approx(0.8)


def test_small_crops_refused():
    v = StaffVote()
    assert not v.want_crop("a", 0.0, 79)
    assert v.want_crop("a", 0.0, 80)


def test_first_five_spaced_1s():
    v = StaffVote()
    v.add("a", 0.0, 0.9)
    assert not v.want_crop("a", 0.5, 120)
    assert v.want_crop("a", 1.0, 120)
    v = StaffVote()
    last = decided(v, [0.9] * 5) - 1.0
    assert not v.want_crop("a", last + 1.0, 120)
    assert not v.want_crop("a", last + 59.9, 120)
    assert v.want_crop("a", last + 60.0, 120)


def recheck(v, probs, t):
    for p in probs:
        t += 60.0
        assert v.want_crop("a", t, 120)
        v.add("a", t, p)
    return t


def test_flip_needs_three_disagreeing_rechecks():
    v = StaffVote()
    t = decided(v, [0.9] * 5)
    t = recheck(v, [0.1, 0.1], t)
    assert v.role("a")[0] == "staff"
    recheck(v, [0.1], t)
    assert v.role("a")[0] == "non_staff"
    v = StaffVote()
    t = decided(v, [0.9] * 5)
    recheck(v, [0.1, 0.9, 0.1], t)
    assert v.role("a")[0] == "staff"


def test_skipped_result_not_counted():
    v = StaffVote()
    for t in (0.0, 1.0, 2.0):
        v.add("a", t, None)
    assert v.role("a") == ("unknown", None)
