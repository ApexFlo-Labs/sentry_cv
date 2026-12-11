"""Enrollment session loop: frames -> faces -> slots -> live lane; finish -> package.

No GStreamer and no model code here (both come in as arguments), so tests can drive it with stubs.
Pictures (preview frames, crops) stay in memory only; nothing is written to disk except the status file.
"""
import base64
import datetime
import json
import os
import queue
import sys
import threading
import uuid
from dataclasses import replace

import cv2
import numpy as np

from enrollment import package
from enrollment.session import ENDED, LOCK_IOU, _iou
from enrollment.slots import Candidate, passes_gates, score_for, slot_for

EXIT = {"done": 0, "cancelled": 3, "expired": 4, "idle_timeout": 5, "failed": 1}
PREVIEW_SIDE = 640
PREVIEW_QUALITY = 70
DEFAULT_IDLE_SECONDS = 300.0
MAX_JPEG_BYTES = 1 << 20
MAX_PENDING_COMMANDS = 64
RELOCK_SHOW_SECONDS = 1.0   # `relocked` stays the guidance at least this long and until one status carried it
RELOCK_HOLD_SECONDS = 2.0   # no new candidates this long after a re-lock (the operator must see the switch first)


def idle_seconds():
    v = os.environ.get("ENROLL_IDLE_SECONDS")
    return DEFAULT_IDLE_SECONDS if v in (None, "") else float(v)


def exit_code(session):
    if session.state == "expired":
        return EXIT["idle_timeout"] if session.reason == "idle_timeout" else EXIT["expired"]
    return EXIT.get(session.state, EXIT["failed"])


def _utc(ts, ms=False):
    d = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S") + (f".{d.microsecond // 1000:03d}Z" if ms else "Z")


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _norm_box(box, size):
    w, h = size
    if not w or not h:
        return None
    x1, y1, x2, y2 = box
    c = lambda v, d: min(1.0, max(0.0, float(v) / d))  # noqa: E731
    return (c(x1, w), c(y1, h), c(x2, w), c(y2, h))


def _bbox(t):
    return None if t is None else {"x1": t[0], "y1": t[1], "x2": t[2], "y2": t[3]}


def preview_jpeg(bgr):
    """Longest side <= 640 px, JPEG quality 70, bytes in memory only."""
    h, w = bgr.shape[:2]
    s = PREVIEW_SIDE / max(h, w)
    if s < 1.0:
        bgr = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_QUALITY])
    if not ok:
        raise RuntimeError("preview JPEG encoding failed")
    return enc.tobytes()


def sharpness(chip):
    """Variance of the Laplacian on the aligned chip (not a model)."""
    return float(cv2.Laplacian(cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def make_submit(session, camera_id, deployment_id, config_revision):
    """submit_fn(approved, started_at, ended_at) -> SubmitResult: build the face_enrollment package and submit through the shared scheduler."""
    def submit_fn(approved, started_at, ended_at):
        manifest, parts = package.build_package(session, camera_id, deployment_id, config_revision, approved,
                                                started_at=started_at, ended_at=ended_at)
        return package.submit(manifest, parts)
    return submit_fn


def write_status(path, session, wallclock):
    """Supervisor-facing {session_id, state, reason, updated_at}; atomic replace in the same directory."""
    if path is None:
        return
    tmp = f"{path}.part"
    with open(tmp, "w") as f:
        json.dump({"session_id": session.session_id, "state": session.state, "reason": session.reason,
                   "updated_at": _utc(wallclock())}, f)
    os.replace(tmp, path)


def _log(event, **kw):
    print(json.dumps({"event": event, **kw}), file=sys.stderr, flush=True)


class _Poller(threading.Thread):
    """Long-polls lane.commands() so the frame loop never blocks on it."""

    def __init__(self, lane):
        super().__init__(daemon=True)
        self.lane = lane
        self.q = queue.Queue(maxsize=MAX_PENDING_COMMANDS)
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            if self.q.full():
                self.stop.wait(.05)
                continue
            try:
                for c in self.lane.commands():
                    while not self.stop.is_set():
                        try:
                            self.q.put(c, timeout=.1)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:  # noqa: BLE001 - lane is best effort
                _log("live_poll_error", error=type(exc).__name__)
            if not self.lane.lane_up:
                self.stop.wait(0.5)

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out


class _Loop:
    def __init__(self, models, lane, session, submit_fn, clock, wallclock, preview_interval, status_file):
        self.m, self.lane, self.s = models, lane, session
        self.submit_fn, self.clock, self.wallclock = submit_fn, clock, wallclock
        self.preview_interval = preview_interval
        self.status_file = status_file
        self.seq = 0
        self.outbox = []
        self.lane_generation = None
        self.last_preview = None
        self.last_status = session.status()
        self.written = None
        self.prev_locked = None    # last locked box (kept over no-face frames, as Session does)
        self.relock_at = None      # clock of the last re-lock
        self.relock_sent = True    # a status carrying `relocked` has gone out since then

    # ---- messages ----------------------------------------------------
    def _seq(self):
        self.seq += 1
        return self.seq

    def status_msg(self, st=None):
        st = st or self.s.status(self.last_status.guidance)
        if st.guidance == "relocked":
            self.relock_sent = True
        msg = {"type": "enrollment_status", "session_id": self.s.session_id, "camera_id": self.s.camera_id,
               "seq": self._seq(), "state": self.s.state, "guidance": st.guidance,
               "face_box": _bbox(_norm_box(st.face_box, self.s.frame_size) if st.face_box else None),
               "slots": self.s.board.live_state()}
        if self.s.reason:
            msg["reason"] = self.s.reason[:200]
        return msg

    def candidate_msg(self, candidate):
        return {"type": "enrollment_candidate", "session_id": self.s.session_id,
                "candidate_id": candidate.candidate_id, "slot": candidate.slot,
                "captured_at": _utc(candidate.captured_at, ms=True),
                "source_frame_id": package.source_frame_id(self.s.session_id, candidate.frame_pts),
                "crop_jpeg": _b64(candidate.crop_jpeg), "yaw": candidate.yaw,
                "pitch": candidate.pitch, "roll": candidate.roll, "quality": candidate.quality}

    def flush(self):
        messages, self.outbox = self.outbox, []
        generation = getattr(self.lane, "generation", None)
        if self.lane.lane_up and generation != self.lane_generation:
            messages = [m for m in messages if m["type"] not in
                        ("enrollment_candidate", "enrollment_preview", "enrollment_status")]
            messages.append(self.status_msg())
            if self.s.state not in ENDED:
                messages.extend(self.candidate_msg(c) for c in self.s.board.candidates())
            if self.lane.send(messages):
                self.lane_generation = generation
        elif messages:
            priority = {"enrollment_command_result": 0, "enrollment_status": 1,
                        "enrollment_candidate": 2, "enrollment_preview": 3}
            messages.sort(key=lambda m: priority[m["type"]])
            self.lane.send(messages)

    def state_changed(self):
        key = (self.s.state, self.s.reason)
        if key != self.written:
            self.written = key
            write_status(self.status_file, self.s, self.wallclock)
            _log("enrollment_state", session_id=self.s.session_id, state=self.s.state, reason=self.s.reason)

    # ---- per frame ---------------------------------------------------
    def frame(self, bgr, pts, now_wall):
        s, m = self.s, self.m
        s.frame_size = (bgr.shape[1], bgr.shape[0])
        st = s.on_faces(m.detect(bgr), pts)
        face = s.locked
        now = self.clock()
        if face is not None:
            # Same rule as Session.on_faces: a new lock never overlaps the previous one by LOCK_IOU. Detected here
            # because Session reports `multiple_faces` over `relocked` and only for one frame.
            if self.prev_locked is not None and _iou(face.box, self.prev_locked) < LOCK_IOU:
                self.relock_at, self.relock_sent = now, False
                _log("enrollment_relocked", session_id=s.session_id)
            self.prev_locked = face.box
        held = self.relock_at is not None and now - self.relock_at < RELOCK_HOLD_SECONDS
        if face is not None and self.relock_at is not None and (
                not self.relock_sent or now - self.relock_at < RELOCK_SHOW_SECONDS):
            st = s.status("relocked")
        elif face is not None and not held and st.guidance not in ("no_face", "too_close"):
            st = self._capture(bgr, pts, face, now_wall)
        self.last_status = st
        if self.last_preview is None or now - self.last_preview >= self.preview_interval:
            self.last_preview = now
            if self.lane.lane_up:   # no preview encoding while nobody can receive it
                self.outbox.append({"type": "enrollment_preview", "session_id": s.session_id,
                                    "camera_id": s.camera_id, "seq": self._seq(),
                                    "captured_at": _utc(now_wall, ms=True), "jpeg": _b64(preview_jpeg(bgr))})
            self.outbox.append(self.status_msg(st))   # status also probes whether the lane is back

    def _capture(self, bgr, pts, face, now_wall):
        s, m, cfg = self.s, self.m, self.s.board.cfg
        try:
            pitch, yaw, roll = m.pose(bgr, face.box)
        except ValueError:
            return s.note_quality("not_a_clear_face", None, None)
        slot = slot_for(yaw, pitch)
        if slot is None or any(e["slot"] == slot and e["state"] == "full" for e in s.board.state()):
            return s.note_quality(None, yaw, pitch)
        try:
            left, top, right, bottom = m.wide_bounds(bgr.shape, face.box)
            crop_jpeg = m.wide_crop(bgr, face.box)
            if len(crop_jpeg) > MAX_JPEG_BYTES:
                return s.note_quality("not_a_clear_face", yaw, pitch)
            crop = cv2.imdecode(np.frombuffer(crop_jpeg, np.uint8), cv2.IMREAD_COLOR)
            if crop is None:
                return s.note_quality("not_a_clear_face", yaw, pitch)
            x1, y1, x2, y2 = face.box
            local_face = replace(face, box=(x1-left, y1-top, x2-left, y2-top),
                                 landmarks=face.landmarks - (left, top))
            chip = m.chip(crop, local_face)
        except ValueError:
            return s.note_quality("not_a_clear_face", yaw, pitch)
        width = face.box[2] - face.box[0]
        sharp = sharpness(chip)
        reason = passes_gates(width, face.score, roll, sharp, 1.0, slot, cfg)  # cheap gates first
        if reason is None:
            emb, ada_norm, mirror = m.embed_mirror(chip)   # two AdaFace runs: vector reused for the mirror check
            mirror = float(np.clip(mirror, -1.0, 1.0))
            reason = passes_gates(width, face.score, roll, sharp, mirror, slot, cfg)
        st = s.note_quality(reason, yaw, pitch)
        if reason is not None:
            return st
        score = score_for(mirror, face.score, ada_norm, sharp, slot)
        quality = {"score": float(min(1.0, max(0.0, score))), "mirror_cos": mirror,
                   "detector_confidence": float(min(1.0, max(0.0, face.score))),
                   "sharpness": sharp, "ada_norm": float(max(0.0, ada_norm))}
        c = Candidate(str(uuid.uuid4()), slot, crop_jpeg, chip, emb, float(yaw), float(pitch),
                      float(roll), quality, score, int(pts),
                      _norm_box((left, top, right, bottom), s.frame_size), now_wall)
        if not s.board.offer(c):
            return st
        self.outbox.append(self.candidate_msg(c))
        return s.status()

    # ---- finish ------------------------------------------------------
    def finish(self, started_at):
        """Bounded: submit's own retries (package.submit) and nothing else; not ok -> failed."""
        approved = self.s.board.approved()
        self.state_changed()
        self.outbox.append(self.status_msg())
        self.flush()
        # The chip is aligned from the exact candidate JPEG approved by the operator.
        approved = [replace(candidate, embedding=self.m.embed(candidate.chip)[0]) for candidate in approved]
        result = self.submit_fn(approved, started_at, self.wallclock())
        _log("enrollment_submit", session_id=self.s.session_id, status=result.status, ok=result.ok,
             reason=result.reason, crops=len(approved))
        if result.ok:
            self.s.mark_done()
        else:
            self.s.mark_failed(result.reason or "submit_failed")


def run_session(frames, models, lane, session, submit_fn, clock, wallclock, preview_interval=0.5,
                status_file=None):
    """Run one session to its end and return the exit code (EXIT).

    frames yields (bgr, pts) or None (no frame yet: the loop still ticks and polls).
    """
    loop = _Loop(models, lane, session, submit_fn, clock, wallclock, preview_interval, status_file)
    started_at = wallclock()
    poller = _Poller(lane)
    loop.state_changed()
    loop.outbox.append(loop.status_msg())
    loop.flush()
    poller.start()
    last_frame = clock()
    try:
        for item in frames:
            session.tick()                      # clock first: on_command does not check it
            if session.state not in ENDED:
                for cmd in poller.drain():
                    loop.outbox.append(session.on_command(cmd))
            if session.state == "finishing":
                loop.finish(started_at)
            if session.state in ENDED:
                break
            if item is None:
                if clock() - last_frame > session.idle_seconds:
                    session.mark_failed("stream_lost")
                    break
            else:
                last_frame = clock()
                loop.frame(item[0], item[1], wallclock())
            loop.flush()
            loop.state_changed()
        else:
            session.mark_failed("stream_ended")
    except Exception as exc:  # noqa: BLE001 - any failure ends the session; the camera goes back
        _log("enrollment_error", session_id=session.session_id, error=type(exc).__name__, detail=str(exc)[:200])
        session.mark_failed("internal_error")
    finally:
        poller.stop.set()
        close = getattr(frames, "close", None)
        if close:
            close()
    loop.state_changed()
    loop.outbox.append(loop.status_msg())
    loop.flush()
    close_lane = getattr(lane, "close", None)
    if close_lane:
        close_lane()
    poller.join(timeout=2)
    return exit_code(session)
