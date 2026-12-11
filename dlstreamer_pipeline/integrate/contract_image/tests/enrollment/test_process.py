"""Enrollment session process: run_session with stub models + the real fake agent, and the real CLI on turn.mkv."""
import datetime
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest

from enrollment import ws_live
from enrollment.__main__ import EXIT, make_submit, run_session
from enrollment.package import SubmitResult
from enrollment.session import FaceObs, Session
from enrollment.slots import Gates, SlotBoard
from test_v9_wire import SCHEMAS, V8HandoffScheduler
from enrollment_handoff import EnrollmentHandoffServer
from unittest.mock import patch

HERE = Path(__file__).resolve()
CI = HERE.parents[2]                   # contract_image
REPO = HERE.parents[5]                 # .../option-a
AGENT = CI / "tests" / "fault_agent.py"
FIX = Path("/home/admin1/Documents/face-enrollment-2026-12-10/fixtures")
SCRFD = REPO / "models/traffic-v11/face/openvino/scrfd_500m.onnx"
ADA = REPO / "models/traffic-v11/face/openvino/adaface_ir101_int8.xml"
WHENET = REPO / "dlstreamer_pipeline/integrate/models/whenet_fp16.xml"
W, H = 1920, 1080

# (yaw, pitch) inside each of the 7 slots (slots.py sign conventions)
POSES = [(0, 0), (-30, 0), (30, 0), (-60, 0), (60, 0), (0, 20), (0, -20)]


# ---------------------------------------------------------------- fake agent
class Agent:
    def __init__(self, tmp, script=None, mode="ok"):
        tmp.mkdir(parents=True, exist_ok=True)
        self.sock = str(tmp / "a.sock")
        self.live_log = tmp / "live.jsonl"
        self.faces = tmp / "faces"
        self.observations = tmp / "obs.jsonl"
        self.attempts = tmp / "attempts.jsonl"
        (tmp / "mode").write_text(mode)
        cmd = [sys.executable, str(AGENT), "--socket", self.sock, "--schemas", str(SCHEMAS), "--log", str(tmp / "p.jsonl"),
               "--status", str(tmp / "s.json"), "--mode-file", str(tmp / "mode"), "--attempts", str(self.attempts),
               "--live-log", str(self.live_log), "--save-faces", str(self.faces), "--observations", str(self.observations)]
        if script is not None:
            (tmp / "script.json").write_text(json.dumps(script))
            cmd += ["--live-script", str(tmp / "script.json")]
        self.proc = subprocess.Popen(cmd)
        for _ in range(100):
            if Path(self.sock).exists():
                break
            time.sleep(0.05)

    def log(self):
        if not self.live_log.exists():
            return []
        return [json.loads(x) for x in self.live_log.read_text().splitlines()]

    def messages(self, kind):
        return [r["message"] for r in self.log() if r["message"].get("type") == kind]

    def observations_stored(self):
        if not self.observations.exists():
            return []
        return [json.loads(x) for x in self.observations.read_text().splitlines()]

    def faces_stored(self):
        return [json.loads(p.read_text()) for p in sorted(self.faces.glob("*.json"))] if self.faces.exists() else []

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(5)


@pytest.fixture
def agents(tmp_path):
    made = []

    def mk(**kw):
        a = Agent(tmp_path / f"agent{len(made)}", **kw)
        made.append(a)
        return a
    yield mk
    for a in made:
        a.stop()


# ---------------------------------------------------------------- stub models
class StubModels:
    """Scripted detector / pose / embeddings; a new distinct embedding per call."""

    def __init__(self, poses=POSES, box=(860.0, 380.0, 1060.0, 620.0)):
        self.poses = poses
        self.box = box
        self.n = 0
        self.e = 0
        rng = np.random.default_rng(1)
        self._chip = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)

    def detect(self, bgr):
        x1, y1, x2, y2 = self.box
        lm = np.array([[x1 + 60, y1 + 90], [x2 - 60, y1 + 90], [(x1 + x2) / 2, y1 + 130],
                       [x1 + 70, y2 - 60], [x2 - 70, y2 - 60]], np.float32)
        return [FaceObs(box=self.box, score=0.9, landmarks=lm, track_key=-1)]

    def pose(self, bgr, box):
        yaw, pitch = self.poses[self.n % len(self.poses)]
        self.n += 1
        return float(pitch), float(yaw), 1.0

    def chip(self, bgr, face):
        return self._chip.copy()

    def embed(self, chip):
        v = np.zeros(512, np.float32)
        v[self.e % 512] = 1.0
        self.e += 1
        return v, 22.0

    def mirror_cos(self, chip):
        return 0.9

    def embed_mirror(self, chip):
        e, n = self.embed(chip)
        return e, n, self.mirror_cos(chip)

    @staticmethod
    def wide_bounds(shape, box):
        from enrollment.faces import EnrollmentModels
        return EnrollmentModels.wide_bounds(shape, box)

    def wide_crop(self, bgr, box):
        l, t, r, b = self.wide_bounds(bgr.shape, box)
        return cv2.imencode(".jpg", bgr[t:b, l:r], [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tobytes()


def synthetic_frames(fps=16):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    i = 0
    while True:
        time.sleep(1.0 / fps)
        base[450:480, 910:940, 0] = i % 255
        yield base, i * int(1e9 / fps)
        i += 1


def make_session(sid, expires_in=60.0, idle=300.0):
    return Session(sid, "cam-07", time.monotonic() + expires_in, idle, SlotBoard(Gates()), (W, H))


def run(agent_sock, session, models=None, frames=None, lane=None, **kw):
    lane = lane or ws_live.LiveLane(agent_sock, session.session_id, wait=1)
    submit = make_submit(session, "cam-07", "north-yard", 21)
    with patch("enrollment_handoff.socket_path", return_value=str(Path(agent_sock).with_name("cv.sock"))):
        scheduler = V8HandoffScheduler({}, agent_sock, Path(agent_sock).with_name("handoff.json")).start()
        ingress = EnrollmentHandoffServer(scheduler)
        try:
            return run_session(frames or synthetic_frames(), models or StubModels(), lane, session, submit,
                               time.monotonic, time.time, **kw)
        finally:
            scheduler.close()
            ingress.close()


def assert_no_invalid(agent):
    bad = [r for r in agent.log() if r.get("invalid")]
    assert not bad, bad[:3]


# ---------------------------------------------------------------- run_session tests
def test_fills_slots_and_finishes(agents, tmp_path):
    a = agents(script=[{"when": "candidate", "send": {"type": "approve"}},
                       {"when": "can_finish", "send": {"type": "finish"}}])
    sid = str(uuid.uuid4())
    status_file = tmp_path / "status.json"
    t0 = time.time()
    code = run(a.sock, make_session(sid), status_file=status_file)
    assert code == EXIT["done"] == 0
    st = json.loads(status_file.read_text())
    assert (st["session_id"], st["state"]) == (sid, "done")
    obs = a.observations_stored()
    assert len(obs) == 1 and obs[0]["event_type"] == "face_enrollment"
    assert obs[0]["enrollment"]["session_id"] == sid and obs[0]["use_case_id"] is None
    faces = a.faces_stored()
    assert 6 <= len(faces) <= 9, len(faces)
    slots = [f["evidence"]["slot"] for f in faces]
    non_front = [s for s in slots if s != "front"]
    assert len(non_front) == len(set(non_front)) and slots.count("front") <= 3 and "front" in slots
    for f in faces:
        assert "presence_id" not in f["embedding"] and f["embedding"]["evidence_id"] == f["evidence"]["evidence_id"]
        bb = f["evidence"]["source_bbox_normalized"]
        assert 0 <= bb["x1"] < bb["x2"] <= 1 and 0 <= bb["y1"] < bb["y2"] <= 1
        cap = _utc(f["evidence"]["captured_at"])
        assert t0 - 1 <= cap <= time.time() + 1
    assert_no_invalid(a)
    statuses = a.messages("enrollment_status")
    assert statuses and statuses[-1]["state"] == "done"
    boxes = [s["face_box"] for s in statuses if s["face_box"]]
    assert boxes and all(0 <= b["x1"] < b["x2"] <= 1 for b in boxes)
    assert abs(boxes[0]["x1"] - 860 / W) < 1e-6
    results = a.messages("enrollment_command_result")
    assert any(r["ok"] for r in results)


def test_cancel(agents, tmp_path):
    a = agents(script=[{"when": "candidate", "send": {"type": "approve"}},
                       {"when": "after_seconds", "value": 2, "send": {"type": "cancel"}}])
    sid = str(uuid.uuid4())
    code = run(a.sock, make_session(sid), status_file=tmp_path / "st.json")
    assert code == EXIT["cancelled"] == 3
    assert json.loads((tmp_path / "st.json").read_text())["state"] == "cancelled"
    assert a.observations_stored() == [] and not a.attempts.exists()
    assert a.messages("enrollment_status")[-1]["state"] == "cancelled"
    assert_no_invalid(a)


def test_expiry(agents, tmp_path):
    a = agents()
    t0 = time.monotonic()
    code = run(a.sock, make_session(str(uuid.uuid4()), expires_in=5), status_file=tmp_path / "st.json")
    assert code == EXIT["expired"] == 4
    assert 4.5 <= time.monotonic() - t0 < 9
    st = json.loads((tmp_path / "st.json").read_text())
    assert (st["state"], st["reason"]) == ("expired", "expired")
    assert a.observations_stored() == []


def test_live_disconnect_retains_capture_until_expiry(agents, tmp_path, monkeypatch):
    monkeypatch.setenv("ENROLL_IDLE_SECONDS", "5")
    from enrollment.__main__ import idle_seconds
    a = agents()
    sid = str(uuid.uuid4())
    session = make_session(sid, expires_in=7, idle=idle_seconds())
    threading.Timer(1.0, a.stop).start()
    t0 = time.monotonic()
    code = run(a.sock, session, status_file=tmp_path / "st.json")
    assert code == EXIT["expired"] == 4
    assert 6.5 <= time.monotonic() - t0 < 12
    st = json.loads((tmp_path / "st.json").read_text())
    assert (st["state"], st["reason"]) == ("expired", "expired")


class TwoFaceModels(StubModels):
    """Locked person A moves a little each frame next to a small bystander B; at `switch_at` A jumps away (A2,
    no overlap with A): the session must re-lock. track_key tags which face a chip came from."""

    def __init__(self, switch_after):
        super().__init__()
        self.switch_after = switch_after
        self.t0 = None
        self.switched_at = None
        self.frame = 0
        self.chips = []          # (time, track_key)
        self.e_n = 0

    def detect(self, bgr):
        now = time.time()
        self.t0 = self.t0 or now
        self.frame += 1
        lm = super().detect(bgr)[0].landmarks
        dx = 2.0 * (self.frame % 10)
        b = FaceObs((200.0, 300.0, 300.0, 420.0), 0.9, lm, 1)       # bystander, < half of A
        if now - self.t0 < self.switch_after:
            a = FaceObs((860.0 + dx, 380.0, 1060.0 + dx, 620.0), 0.9, lm, 0)
        else:
            if self.switched_at is None:
                self.switched_at = now
            a = FaceObs((1400.0 + dx, 380.0, 1600.0 + dx, 620.0), 0.9, lm, 2)
        return [b, a]

    def chip(self, bgr, face):
        self.chips.append((time.time(), face.track_key))
        return super().chip(bgr, face)

    def embed(self, chip):
        v, _ = super().embed(chip)
        self.e_n += 1
        return v, 10.0 + 0.05 * self.e_n     # rising score: every new candidate replaces the offered one


def test_relock_shown_and_holds_candidates(agents, tmp_path):
    a = agents()
    m = TwoFaceModels(switch_after=2.0)
    code = run(a.sock, make_session(str(uuid.uuid4()), expires_in=6), models=m)
    assert code == EXIT["expired"]
    assert_no_invalid(a)
    assert m.switched_at is not None
    before = [k for t, k in m.chips if t < m.switched_at]
    after = [k for t, k in m.chips if t >= m.switched_at]
    assert before and set(before) == {0}, "lock must follow the overlapping face A, never the bystander"
    assert after and set(after) == {2}
    log = a.log()
    relocked = [r for r in log if r["message"].get("type") == "enrollment_status" and r["message"]["guidance"] == "relocked"]
    assert relocked, [r["message"].get("guidance") for r in log if r["message"].get("type") == "enrollment_status"]
    assert relocked[0]["t"] >= m.switched_at
    pre = [r for r in log if r["message"].get("type") == "enrollment_status" and r["t"] < m.switched_at]
    assert pre and all(r["message"]["guidance"] != "relocked" for r in pre)
    cands = [r["t"] for r in log if r["message"].get("type") == "enrollment_candidate"]
    assert any(t < m.switched_at for t in cands)
    assert not [t for t in cands if m.switched_at <= t < m.switched_at + 2.0], "candidate within 2 s of a re-lock"
    assert any(t >= m.switched_at + 2.0 for t in cands), "capture resumes after the hold"


class FakeLane:
    """In-memory lane: queued commands, recorded messages."""

    def __init__(self, sid, cmds):
        self.session_id = sid
        self.lane_up = True
        self.sent = []
        self._cmds = list(cmds)

    def send(self, msgs):
        self.sent.extend(msgs)
        return True

    def commands(self):
        time.sleep(0.05)
        out, self._cmds = self._cmds, []
        return out


def test_tick_before_commands():
    sid = str(uuid.uuid4())
    session = make_session(sid, expires_in=0)   # already expired
    lane = FakeLane(sid, [{"type": "cancel", "session_id": sid, "command_id": "c1"}])
    code = run_session(synthetic_frames(), StubModels(), lane, session, lambda *a: SubmitResult(201, True, "stored"),
                       time.monotonic, time.time)
    assert code == EXIT["expired"]


@pytest.mark.parametrize("reason", ["exhausted", "invalid", "bad_ack", "conflict", "not_retryable"])
def test_finish_submit_failure_exits_1(reason, tmp_path):
    sid = str(uuid.uuid4())
    session = make_session(sid)
    calls = []

    class AutoLane(FakeLane):
        def send(self, msgs):
            super().send(msgs)
            for m in msgs:
                if m["type"] == "enrollment_candidate":
                    self._cmds.append({"type": "approve", "session_id": sid, "command_id": "a" + m["candidate_id"][:8],
                                       "candidate_id": m["candidate_id"]})
                if m["type"] == "enrollment_status" and session.board.can_finish() and not calls:
                    self._cmds.append({"type": "finish", "session_id": sid, "command_id": "fin"})
            return True

    def submit(approved, started_at, ended_at):
        calls.append(len(approved))
        return SubmitResult(400 if reason == "invalid" else 0, False, reason)
    lane = AutoLane(sid, [])
    code = run_session(synthetic_frames(), StubModels(), lane, session, submit, time.monotonic, time.time,
                       status_file=tmp_path / "st.json")
    assert code == EXIT["failed"] == 1 and len(calls) == 1 and calls[0] >= 6
    st = json.loads((tmp_path / "st.json").read_text())
    assert (st["state"], st["reason"]) == ("failed", reason)
    assert lane.sent[-1]["type"] == "enrollment_status" and lane.sent[-1]["state"] == "failed"


# ---------------------------------------------------------------- real CLI on turn.mkv
def _need_gpu_host():
    ov = pytest.importorskip("openvino")
    devs = ov.Core().available_devices
    if "GPU" not in devs or "NPU" not in devs:
        pytest.skip(f"GPU/NPU not available: {devs}")
    for p in (SCRFD, ADA, WHENET, FIX / "turn.mkv"):
        if not p.exists():
            pytest.skip(f"missing: {p}")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")


@pytest.fixture
def clip(tmp_path):
    _need_gpu_host()
    d = tmp_path / "clip"
    d.mkdir()
    out = d / "clip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "36", "-t", "10", "-i", str(FIX / "turn.mkv"), "-c", "copy",
                    str(out)], check=True)
    secret = d / "camera-url"
    secret.write_text(out.resolve().as_uri() + "\n")
    return secret


def cli(secret, sock, status_file, sid, env_extra=None, expires_in=120, timeout=120):
    expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=expires_in)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    env = dict(os.environ, SENTINEL_DELIVERY_AGENT_SOCKET=sock, **(env_extra or {}))
    cmd = [sys.executable, "-m", "enrollment", "--camera-id", "cam-07", "--source", f"file:{secret}",
           "--session-id", sid, "--expires-at", expires, "--deployment-id", "north-yard", "--config-revision", "21",
           "--fps", "8", "--status-file", str(status_file),
           "--scrfd", str(SCRFD), "--whenet", str(WHENET), "--adaface", str(ADA)]
    return subprocess.run(cmd, cwd=CI, env=env, timeout=timeout, capture_output=True, text=True)


def _utc(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def test_real_models_on_fixture(agents, clip, tmp_path):
    a = agents(script=[{"when": "candidate", "send": {"type": "approve"}},
                       {"when": "after_seconds", "value": 20, "send": {"type": "cancel"}}])
    sid = str(uuid.uuid4())
    r = cli(clip, a.sock, tmp_path / "status.json", sid)
    assert r.returncode == 3, r.stderr[-3000:]
    assert_no_invalid(a)
    cands = a.messages("enrollment_candidate")
    assert cands, "no candidate from the real models"
    assert all(c["crop_jpeg"]["bytes"] > 1000 and c["crop_jpeg"].get("width", 0) >= 112 for c in cands)
    previews = a.messages("enrollment_preview")
    assert len(previews) >= 10
    assert all(max(p["jpeg"]["width"], p["jpeg"]["height"]) <= 640 for p in previews)
    times = [_utc(p["captured_at"]) for p in previews]
    assert all(b - a_ >= 0.49 for a_, b in zip(times, times[1:])), "more than 2 previews per second"
    assert a.messages("enrollment_status")[-1]["state"] == "cancelled"
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "cancelled"


def test_no_disk_writes(agents, clip, tmp_path):
    a = agents(script=[{"when": "candidate", "send": {"type": "approve"}},
                       {"when": "after_seconds", "value": 8, "send": {"type": "cancel"}}])
    tmpdir = tmp_path / "TMP"
    tmpdir.mkdir()
    status = tmpdir / "status.json"
    before = sorted(p for p in clip.parent.rglob("*"))
    r = cli(clip, a.sock, status, str(uuid.uuid4()), env_extra={"TMPDIR": str(tmpdir)})
    assert r.returncode == 3, r.stderr[-3000:]
    assert sorted(tmpdir.rglob("*")) == [status]
    assert sorted(p for p in clip.parent.rglob("*")) == before
    assert "jpeg" not in r.stderr.lower() and len(r.stderr) < 20000
