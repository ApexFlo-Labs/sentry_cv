import numpy as np
import pytest

from enrollment.session import FaceObs, Session
from enrollment.slots import Candidate, Gates, SlotBoard

W, H = 1920, 1080
SID = "11111111-1111-4111-8111-111111111111"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def face(x1, y1, x2, y2, key=1, score=0.9):
    return FaceObs((x1, y1, x2, y2), score, np.zeros((5, 2)), key)


def cand(cid, slot, seed, score=0.5, yaw=0.0, pitch=0.0):
    rng = np.random.default_rng(seed)
    return Candidate(cid, slot, f"jpeg{seed}".encode(), np.zeros((1,)),
                     rng.normal(size=512), yaw, pitch, 0.0, {}, score, frame_pts=seed)


def mk(clock=None, board=None, expires=1000.0 + 1800, idle=300.0):
    clock = clock or Clock()
    s = Session(SID, "cam1", expires, idle, board or SlotBoard(Gates()), (W, H), clock)
    return s, clock


def cmd(t, cid="c1", candidate_id=None, sid=SID):
    d = {"type": t, "session_id": sid, "command_id": cid}
    if candidate_id:
        d["candidate_id"] = candidate_id
    return d


def fill_board(board, with_front=True):
    slots = ["front", "left_30", "right_30", "left_60", "right_60", "up", "down"]
    if not with_front:
        slots = slots[1:]
    for i, sl in enumerate(slots):
        c = cand(f"id{i}", sl, i)
        assert board.offer(c)
        assert board.approve(c.candidate_id) is None


def test_lock_largest_central_face():
    s, _ = mk()
    assert s.state == "starting"
    small_far = face(10, 10, 150, 150, 1)
    big_central = face(800, 300, 1100, 700, 2)
    big_edge = face(1500, 300, 1800, 700, 3)
    st = s.on_faces([small_far, big_edge, big_central], 1)
    assert s.state == "capturing"
    assert s.locked is big_central
    assert st.face_box == big_central.box
    assert st.guidance == "multiple_faces"
    st = s.on_faces([big_central], 2)
    assert st.guidance == "ok"


def test_second_face_warns_keeps_lock():
    s, _ = mk()
    a = face(800, 300, 1100, 700, 1)
    s.on_faces([a], 1)
    b = face(100, 300, 250, 500, 2)
    st = s.on_faces([b, face(805, 302, 1105, 702, 1)], 2)
    assert st.guidance == "multiple_faces"
    assert s.locked.box == (805, 302, 1105, 702)


def test_relock_after_track_lost():
    s, _ = mk()
    s.on_faces([face(800, 300, 1100, 700, 1)], 1)
    st = s.on_faces([face(100, 100, 400, 500, 2)], 2)
    assert st.guidance == "relocked"
    assert s.locked.track_key == 2
    assert s.on_faces([face(105, 100, 405, 500, 2)], 3).guidance == "ok"


def test_too_close_and_too_far():
    s, _ = mk()
    assert s.on_faces([face(800, 300, 850, 350)], 1).guidance == "too_far"
    s2, _ = mk()
    assert s2.on_faces([face(0, 300, 400, 700)], 1).guidance == "too_close"
    s3, _ = mk()
    assert s3.on_faces([face(800, 300, 1100, 700)], 1).guidance == "ok"


def test_note_quality_guidance():
    s, _ = mk()
    s.on_faces([face(800, 300, 1100, 700)], 1)
    assert s.note_quality("blurry", 0.0, 0.0).guidance == "blurry"
    # front still missing, face at 30 deg yaw (left_30 slot, needed): hold_still
    assert s.note_quality(None, -30.0, 0.0).guidance == "hold_still"
    # in no slot (yaw 15): front missing, target 0 -> turn_less
    assert s.note_quality(None, 15.0, 0.0).guidance == "turn_less"
    s.on_faces([face(800, 300, 1100, 700)], 2)
    # worse problems win over the gate reason
    s2, _ = mk()
    s2.on_faces([face(800, 300, 1100, 700), face(10, 10, 300, 300, 2)], 1)
    assert s2.note_quality("blurry", 0.0, 0.0).guidance == "multiple_faces"


def test_note_quality_turn_more_and_ok():
    b = SlotBoard(Gates())
    c = cand("f", "front", 1)
    b.offer(c)
    b.approve("f")
    s, _ = mk(board=b)
    s.on_faces([face(800, 300, 1100, 700)], 1)
    # next missing is left_30 (yaw centre -30); face at front -> turn_more
    assert s.note_quality(None, 0.0, 0.0).guidance == "turn_more"
    full = SlotBoard(Gates())
    fill_board(full)
    for i in range(2):
        full.offer(cand(f"x{i}", "front", 100 + i))
        full.approve(f"x{i}")
    s2, _ = mk(board=full)
    s2.on_faces([face(800, 300, 1100, 700)], 1)
    assert s2.note_quality(None, 0.0, 0.0).guidance == "ok"


def test_finish_needs_six_with_front():
    b = SlotBoard(Gates())
    s, _ = mk(board=b)
    s.on_faces([face(800, 300, 1100, 700)], 1)
    r = s.on_command(cmd("finish"))
    assert r == {"type": "enrollment_command_result", "session_id": SID, "command_id": "c1",
                 "ok": False, "reason": "insufficient_approved_crops"}
    assert s.state == "capturing"
    fill_board(b, with_front=False)  # 6 crops, no front
    assert s.on_command(cmd("finish", "c2"))["reason"] == "front_required"
    b2 = SlotBoard(Gates())
    fill_board(b2)
    s2, _ = mk(board=b2)
    s2.on_faces([face(800, 300, 1100, 700)], 1)
    r = s2.on_command(cmd("finish"))
    assert r["ok"] is True and r["reason"] == ""
    assert s2.state == "finishing"
    s2.mark_done()
    assert s2.state == "done"
    s3, _ = mk(board=b2)
    s3.on_command(cmd("finish"))
    s3.mark_failed("submit_failed")
    assert s3.state == "failed" and s3.reason == "submit_failed"


def test_cancel_ends_without_crops():
    s, _ = mk()
    r = s.on_command(cmd("cancel"))
    assert r["ok"] is True
    assert s.state == "cancelled"
    assert s.board.approved() == []


def test_expiry():
    s, c = mk(expires=1100.0)
    assert s.tick() is None
    c.t = 1100.5
    assert s.tick() == "expired"
    assert s.state == "expired"


def test_lane_idle_is_not_a_capture_deadline():
    s, clock = mk()
    s.on_faces([], 1)
    clock.t += s.idle_seconds + 1
    assert s.tick() is None
    clock.t = s.expires_at
    assert s.tick() == "expired"


def test_no_face_does_not_end_session():
    s, c = mk()
    for i in range(50):
        c.t += 20
        assert s.on_faces([], i).guidance == "no_face"
        assert s.tick() is None
    assert s.state == "capturing"


def test_stale_and_duplicate_commands():
    b = SlotBoard(Gates())
    a1 = cand("a1", "front", 1, score=0.4)
    a2 = cand("a2", "front", 2, score=0.8)
    b.offer(a1)
    b.offer(a2)  # replaces a1
    s, _ = mk(board=b)
    s.on_faces([face(800, 300, 1100, 700)], 1)
    assert s.on_command(cmd("approve", "c1", "a1"))["reason"] == "unknown_candidate"
    assert s.on_command(cmd("approve", "c2", "zz"))["reason"] == "unknown_candidate"
    r = s.on_command(cmd("approve", "c3", "a2"))
    assert r["ok"] is True
    assert s.on_command(cmd("approve", "c4", "a2")) == {
        "type": "enrollment_command_result", "session_id": SID, "command_id": "c4",
        "ok": False, "reason": "already_approved"}
    assert s.on_command(cmd("approve", "c5", "a2", sid="other"))["reason"] == "wrong_session"
    s.on_command(cmd("cancel", "c6"))
    r = s.on_command(cmd("approve", "c7", "a2"))
    assert r["ok"] is False and r["reason"] == "session_ended"
    assert s.on_command(cmd("bogus", "c8"))["reason"] in ("session_ended", "unknown_command")


def test_reject_and_unknown_type():
    b = SlotBoard(Gates())
    b.offer(cand("a1", "front", 1))
    s, _ = mk(board=b)
    assert s.on_command(cmd("reject", "c1", "a1"))["ok"] is True
    assert s.on_command(cmd("bogus", "c2"))["reason"] == "unknown_command"


def test_every_guidance_validates_against_live_schema():
    import json
    import pathlib
    import jsonschema
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2]
                         / "runtime/image_schema_v9_hos/enrollment-live.schema.json").read_text())
    values = ["no_face", "multiple_faces", "too_far", "too_close", "blurry", "tilted",
              "not_a_clear_face", "relocked", "turn_more", "turn_less", "hold_still", "ok"]
    s, _ = mk()
    s.on_faces([face(800, 300, 1100, 700)], 1)
    for g in values:
        st = s.status(g)
        msg = {"type": "enrollment_status", "session_id": SID, "camera_id": "cam1", "seq": 0,
               "state": st.state, "guidance": st.guidance, "face_box": None, "slots": s.board.live_state()}
        jsonschema.validate(msg, schema)
    assert set(values) == {"no_face", "multiple_faces", "too_far", "too_close", "blurry", "tilted",
                           "not_a_clear_face", "relocked", "turn_more", "turn_less",
                           "hold_still", "ok"}


def test_repeated_command_returns_same_outcome_and_conflicting_reuse_is_rejected():
    b = SlotBoard()
    candidate = cand("a1", "front", 1)
    assert b.offer(candidate)
    s, _ = mk(board=b)
    approve = cmd("approve", "r1", candidate.candidate_id)
    first = s.on_command(approve)
    assert first["ok"] and s.on_command(dict(approve)) == first
    assert s.on_command(cmd("reject", "r1", candidate.candidate_id))["reason"] == "command_conflict"
    assert len(b.approved()) == 1
    assert s.on_command(cmd("reject", "r2", candidate.candidate_id))["ok"]
    assert not b.approved()
    assert s.on_command(approve) == first


def test_expiry_and_cancel_do_not_abandon_an_accepted_finish():
    board = SlotBoard()
    fill_board(board)
    s, clock = mk(board=board)
    command = cmd("finish", "f1")
    accepted = s.on_command(command)
    assert accepted["ok"]
    clock.t = s.expires_at + 1
    assert s.tick() is None
    assert s.on_command(command) == accepted
    assert not s.on_command(cmd("cancel", "r1"))["ok"]
    assert s.state == "finishing"
