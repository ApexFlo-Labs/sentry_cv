"""Enrollment session state machine and person lock.

Pure Python + numpy: no I/O, no models. The clock is injected. The per-frame
model results come from the process loop and are fed back via note_quality().
"""
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from enrollment.slots import SLOTS, Gates, slot_for

ACTIVE = ("starting", "capturing")
ENDED = ("done", "cancelled", "expired", "failed")
EDGE_PX = 2.0
LOCK_IOU = 0.3
MAX_SESSION_COMMANDS = 4096


@dataclass(frozen=True)
class FaceObs:
    box: tuple          # x1, y1, x2, y2 in source-frame pixels
    score: float
    landmarks: np.ndarray  # (5, 2)
    track_key: int


@dataclass
class Status:
    guidance: str
    face_box: Optional[tuple]
    slots: list
    state: str


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _area(f):
    return max(0.0, f.box[2] - f.box[0]) * max(0.0, f.box[3] - f.box[1])


def _centre_dist(f, cx, cy):
    return ((f.box[0] + f.box[2]) / 2 - cx) ** 2 + ((f.box[1] + f.box[3]) / 2 - cy) ** 2


class Session:
    def __init__(self, session_id, camera_id, expires_at, idle_seconds, board,
                 frame_size, clock: Callable[[], float] = time.monotonic):
        self.session_id = session_id
        self.camera_id = camera_id
        self.expires_at = expires_at
        self.idle_seconds = idle_seconds
        self.board = board
        self.frame_size = frame_size
        self._clock = clock
        self._gates = Gates.from_env()
        self.state = "starting"
        self.reason = ""
        self.locked: Optional[FaceObs] = None
        self._prev_box = None
        self._commands = {}
        self._base = "ok"       # guidance from on_faces (lock level problems)

    # ---- person lock -------------------------------------------------
    def _pick(self, faces):
        """Largest face; among faces at least half as large as the biggest,
        the one nearest the frame centre."""
        cx, cy = self.frame_size[0] / 2, self.frame_size[1] / 2
        biggest = max(_area(f) for f in faces)
        pool = [f for f in faces if _area(f) >= 0.5 * biggest]
        return min(pool, key=lambda f: (_centre_dist(f, cx, cy), -_area(f)))

    def on_faces(self, faces, frame_pts) -> Status:
        if self.state == "starting":
            self.state = "capturing"
        relocked = False
        if not faces:
            self.locked = None
            self._base = "no_face"
            return self.status()
        keep = None
        if self._prev_box is not None:
            best = max(faces, key=lambda f: _iou(f.box, self._prev_box))
            if _iou(best.box, self._prev_box) >= LOCK_IOU:
                keep = best
        if keep is None:
            keep = self._pick(faces)
            relocked = self._prev_box is not None
        self.locked = keep
        self._prev_box = keep.box
        w, h = self.frame_size
        x1, y1, x2, y2 = keep.box
        if len(faces) > 1:
            self._base = "multiple_faces"
        elif x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= w - EDGE_PX or y2 >= h - EDGE_PX:
            self._base = "too_close"
        elif x2 - x1 < self._gates.min_face_px:
            self._base = "too_far"
        elif relocked:
            self._base = "relocked"
        else:
            self._base = "ok"
        return self.status()

    # ---- guidance ----------------------------------------------------
    def status(self, guidance=None) -> Status:
        return Status(guidance or self._base,
                      self.locked.box if self.locked else None,
                      self.board.state(), self.state)

    def _pose_guidance(self, yaw, pitch):
        target = self.board.next_missing()
        if target is None or yaw is None or pitch is None:
            return "ok"
        here = slot_for(yaw, pitch)
        needy = {e["slot"] for e in self.board.state() if e["state"] in ("empty", "offered")}
        if here in needy:
            return "hold_still"
        r = SLOTS[target]
        ty, tp = sum(r.yaw) / 2, sum(r.pitch) / 2
        dy, dp = ty - yaw, tp - pitch
        if abs(dy) >= abs(dp):
            return "turn_more" if abs(ty) > abs(yaw) else "turn_less"
        return "turn_more" if abs(tp) > abs(pitch) else "turn_less"

    def note_quality(self, reason, yaw, pitch) -> Status:
        if self._base != "ok":
            return self.status()
        if reason:
            return self.status(reason)
        return self.status(self._pose_guidance(yaw, pitch))

    # ---- lane / time -------------------------------------------------
    def tick(self):
        if self.state in ACTIVE and self._clock() >= self.expires_at:
            return self._end("expired", "expired")
        return None

    def _end(self, state, reason):
        self.state = state
        self.reason = reason
        return reason

    # ---- commands ----------------------------------------------------
    def _result(self, cmd, ok, reason=""):
        return {"type": "enrollment_command_result", "session_id": self.session_id,
                "command_id": cmd.get("command_id", ""), "ok": ok, "reason": reason}

    def on_command(self, cmd) -> dict:
        if cmd.get("session_id") != self.session_id:
            return self._result(cmd, False, "wrong_session")
        command_id = cmd.get("command_id")
        content = (cmd.get("type"), cmd.get("candidate_id"))
        previous = self._commands.get(command_id)
        if previous is not None:
            return previous[1] if previous[0] == content else self._result(cmd, False, "command_conflict")
        if len(self._commands) >= MAX_SESSION_COMMANDS:
            if self.state in ACTIVE:
                self.mark_failed("command_limit")
            return self._result(cmd, False, "session_ended")
        result = self._apply_command(cmd)
        self._commands[command_id] = content, result
        return result

    def _apply_command(self, cmd):
        if self.state in ENDED:
            return self._result(cmd, False, "session_ended")
        if self.state == "finishing":
            return self._result(cmd, False, "finishing")
        t = cmd.get("type")
        if t in ("approve", "reject"):
            cid = cmd.get("candidate_id")
            if not cid:
                return self._result(cmd, False, "unknown_candidate")
            err = (self.board.approve if t == "approve" else self.board.reject)(cid)
            return self._result(cmd, err is None, err or "")
        if t == "finish":
            reason = self.board.finish_error()
            if reason is not None:
                return self._result(cmd, False, reason)
            self.state = "finishing"
            return self._result(cmd, True)
        if t == "cancel":
            self._end("cancelled", "cancelled")
            return self._result(cmd, True)
        return self._result(cmd, False, "unknown_command")

    def mark_done(self):
        if self.state == "finishing":
            self.state = "done"

    def mark_failed(self, reason):
        if self.state not in ENDED:
            self._end("failed", reason)
