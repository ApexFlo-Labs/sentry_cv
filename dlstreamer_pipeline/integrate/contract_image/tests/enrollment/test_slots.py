"""Angle slots, quality gates, no-repeat selection."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from enrollment import slots as S  # noqa: E402
from enrollment.slots import Candidate, Gates, SlotBoard, passes_gates, slot_for  # noqa: E402

_n = [0]


def emb(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v * (20.0 / np.linalg.norm(v))


def cand(slot, seed, score=0.5, cid=None, embedding=None):
    _n[0] += 1
    return Candidate(
        candidate_id=cid or f"c{_n[0]}", slot=slot, crop_jpeg=f"jpeg{_n[0]}".encode(),
        chip=np.zeros((112, 112, 3), np.uint8),
        embedding=emb(seed) if embedding is None else embedding,
        yaw=0.0, pitch=0.0, roll=0.0, quality={}, score=score, frame_pts=_n[0])


def test_slot_boundaries():
    assert slot_for(0, 0) == "front"
    assert slot_for(30, 0) in ("left_30", "right_30")
    assert slot_for(-30, 0) in ("left_30", "right_30")
    assert {slot_for(30, 0), slot_for(-30, 0)} == {"left_30", "right_30"}
    assert slot_for(60, 0) in ("left_60", "right_60")
    assert slot_for(42, 0) is None
    assert slot_for(0, 20) == "up" and slot_for(0, -20) == "down"
    assert slot_for(0, 12) is None
    assert slot_for(S.LEFT_YAW_SIGN * 30, 0) == "left_30"
    assert slot_for(-S.LEFT_YAW_SIGN * 60, 0) == "right_60"


def test_better_candidate_replaces_offered():
    b = SlotBoard()
    a, c = cand("front", 1, 0.5), cand("front", 2, 0.7)
    assert b.offer(a) and b.offer(c)
    assert [s for s in b.state() if s["slot"] == "front"][0]["candidate_id"] == c.candidate_id
    assert not b.offer(cand("front", 3, 0.6))
    assert b.approve(a.candidate_id) == "unknown_candidate"
    assert b.approve("nope") == "unknown_candidate"


def test_approved_slot_not_replaced():
    b = SlotBoard()
    a = cand("left_30", 1)
    b.offer(a)
    assert b.approve(a.candidate_id) is None
    assert b.approve(a.candidate_id) == "already_approved"
    assert not b.offer(cand("left_30", 2, 0.99))
    st = [s for s in b.state() if s["slot"] == "left_30"][0]
    assert st["state"] == "full"


def test_front_keeps_three():
    b = SlotBoard()
    for i in range(3):
        c = cand("front", 10 + i)
        assert b.offer(c)
        st = [s for s in b.state() if s["slot"] == "front"][0]["state"]
        assert st == "offered"
        assert b.approve(c.candidate_id) is None
    assert [s for s in b.state() if s["slot"] == "front"][0]["state"] == "full"
    assert not b.offer(cand("front", 99))
    assert len(b.approved()) == 3


def test_duplicate_rejected():
    b = SlotBoard()
    a = cand("front", 1)
    b.offer(a)
    b.approve(a.candidate_id)
    noise = emb(5) * 0.0
    near = a.embedding + noise
    # cosine ~0.97 to a
    other = emb(2)
    u = a.embedding / np.linalg.norm(a.embedding)
    w = other - (other @ u) * u
    w /= np.linalg.norm(w)
    v = 0.97 * u + np.sqrt(1 - 0.97 ** 2) * w
    assert not b.offer(cand("left_30", 0, embedding=v.astype(np.float32)))
    assert b.offer(cand("left_30", 3))
    assert near is not None


def test_rejected_picture_not_reoffered():
    b = SlotBoard()
    a = cand("up", 1)
    b.offer(a)
    assert b.reject(a.candidate_id) is None
    assert b.reject(a.candidate_id) == "unknown_candidate"
    assert not b.offer(cand("up", 0, embedding=a.embedding.copy()))
    assert b.offer(cand("up", 2))


def test_can_finish():
    def board(slots):
        b = SlotBoard()
        for i, s in enumerate(slots):
            c = cand(s, 100 + i)
            assert b.offer(c)
            assert b.approve(c.candidate_id) is None
        return b
    assert not board(["front", "left_30", "right_30", "up", "down"]).can_finish()
    assert not board(["left_30", "right_30", "left_60", "right_60", "up", "down"]).can_finish()
    assert board(["front", "left_30", "right_30", "left_60", "right_60", "up"]).can_finish()
    b = SlotBoard()
    assert b.next_missing() == "front"
    assert board(["front", "front", "front"]).next_missing() == "left_30"


def test_gates_reasons():
    g = Gates()
    ok = dict(face_width=120, det_score=0.9, roll=0, sharpness=100, mirror_cos=0.8, slot="front", cfg=g)
    assert passes_gates(**ok) is None
    assert passes_gates(**{**ok, "face_width": 100}) == "too_far"
    assert passes_gates(**{**ok, "det_score": 0.5}) == "not_a_clear_face"
    assert passes_gates(**{**ok, "roll": 30}) == "tilted"
    assert passes_gates(**{**ok, "roll": -30}) == "tilted"
    assert passes_gates(**{**ok, "sharpness": 10}) == "blurry"
    assert passes_gates(**{**ok, "mirror_cos": 0.3}) == "not_a_clear_face"
    assert passes_gates(**{**ok, "mirror_cos": None}) == "not_a_clear_face"
    assert passes_gates(**{**ok, "mirror_cos": 0.1, "slot": "left_60"}) is None
    assert passes_gates(**{**ok, "mirror_cos": None, "slot": "right_60"}) is None


def test_gates_from_env(monkeypatch):
    monkeypatch.setenv("ENROLL_MIN_FACE_PX", "150")
    monkeypatch.setenv("ENROLL_DUP_COSINE", "0.9")
    g = Gates.from_env()
    assert g.min_face_px == 150 and g.dup_cosine == 0.9 and g.min_det_score == 0.6


def test_score_formula():
    assert S.score_for(0.8, 0.9, 25.0, 300, "front") == pytest.approx(0.35 * 0.8 + 0.25 * 0.9 + 0.25 + 0.15)
    assert S.score_for(0.1, 0.9, 50.0, 600, "left_60") == pytest.approx(0.35 * 0.9 + 0.25 * 0.9 + 0.25 + 0.15)


def test_repeated_frame_or_jpeg_cannot_fill_another_position():
    from dataclasses import replace

    board = SlotBoard()
    original = cand("front", 21)
    assert board.offer(original)
    assert board.approve(original.candidate_id) is None

    other = cand("left_30", 22)
    assert not board.offer(replace(other, frame_pts=original.frame_pts))
    assert not board.offer(replace(other, crop_jpeg=original.crop_jpeg))
    assert board.offer(other)


def test_revoking_an_approved_front_crop_releases_only_its_position():
    board = SlotBoard()
    crops = [cand("front", seed) for seed in (10, 11, 12)]
    for crop in crops:
        assert board.offer(crop)
        assert board.approve(crop.candidate_id) is None
    assert not board.offer(cand("front", 13))
    assert board.reject(crops[1].candidate_id) is None
    new = cand("front", 14)
    assert board.offer(new)
    assert board.live_state()[0] == {
        "slot": "front", "capacity": 3,
        "candidates": [
            {"candidate_id": crops[0].candidate_id, "state": "approved"},
            {"candidate_id": crops[2].candidate_id, "state": "approved"},
            {"candidate_id": new.candidate_id, "state": "offered"},
        ],
    }
