"""Live-lane client and face_enrollment package builder."""
import base64
import http.client
import json
import socketserver
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
import pytest
from jsonschema import Draft202012Validator, FormatChecker

from enrollment import live, package
from enrollment.session import Session
from enrollment.slots import Candidate, SLOTS, SlotBoard
from test_contract_schemas import load
from test_v9_wire import SCHEMAS, V8HandoffScheduler
from enrollment_store import EnrollmentStore
from enrollment_handoff import EnrollmentHandoffServer
from unittest.mock import patch


def new_store(tmp_path):
    return EnrollmentStore(SCHEMAS, tmp_path / "packages.jsonl", tmp_path / "status.json", None, 0, 0)

SESSION = "11111111-1111-4111-8111-111111111111"
LIVE = Draft202012Validator(load("enrollment-live.schema.json"), format_checker=FormatChecker())


def assert_live_valid(messages):
    for m in messages:
        LIVE.validate(m)


def jpeg(w=40, h=48):
    ok, buf = cv2.imencode(".jpg", np.random.randint(0, 255, (h, w, 3), np.uint8))
    return buf.tobytes()


def candidates(n=6):
    slots = list(SLOTS)
    out = []
    for i in range(n):
        v = np.zeros(512, np.float32)
        v[i] = 1.0
        out.append(Candidate(str(uuid.uuid4()), slots[i % len(slots)], jpeg(), None, v,
                             0.0, 0.0, 1.5, {"score": .8, "mirror_cos": .9, "detector_confidence": .97,
                                             "sharpness": 140.0, "ada_norm": 22.5}, .8, 1000 + i, (.4, .2, .55, .45)))
    return out


def make_session():
    return Session(SESSION, "cam-07", 1e12, 60, SlotBoard(), (1920, 1080))


class Server:
    """Unix-socket HTTP server in a thread; handler(self_request_handler) fills the reply."""

    def __init__(self, reply):
        self.dir = tempfile.mkdtemp(dir="/tmp")
        self.path = self.dir + "/a.sock"
        self.requests = []
        self.times = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _do(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                outer.requests.append((self.command, self.path, dict(self.headers), body))
                outer.times.append(time.monotonic())
                status, payload = reply(len(outer.requests), self.command, self.path)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _do

        self.srv = socketserver.ThreadingUnixStreamServer(self.path, H)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def submit(self, manifest, parts):
        with patch("enrollment_handoff.socket_path", return_value=self.dir + "/cv.sock"):
            scheduler = V8HandoffScheduler({}, self.path, Path(self.dir) / "status.json").start()
            ingress = EnrollmentHandoffServer(scheduler)
            try:
                return package.submit(manifest, parts)
            finally:
                scheduler.close()
                ingress.close()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def make_server():
    made = []

    def mk(reply):
        s = Server(reply)
        made.append(s)
        return s
    yield mk
    for s in made:
        try:
            s.close()
        except OSError:
            pass


def test_package_validates(tmp_path):
    manifest, parts = package.build_package(make_session(), "cam-07", "north-yard", 21, candidates(6),
                                            started_at=1765360800.0, ended_at=1765361340.0)
    assert set(parts) == {f"evidence_{i}" for i in range(6)}
    ob = manifest["observation"]
    assert ob["event_type"] == "face_enrollment" and "source_frame_id" not in ob
    assert ob["use_case_id"] is None and ob["enrollment"]["crop_count"] == 6
    for e in manifest["embeddings"]:
        assert "presence_id" not in e and "use_case_id" not in e
        assert e["enrollment_session_id"] == SESSION
    assert manifest["evidence"][0]["metadata"]["source_frame_id"] == package.source_frame_id(SESSION, 1000)
    assert manifest["evidence"][0]["metadata"]["width"] == 40
    status, ack = new_store(tmp_path).accept(manifest, parts)
    assert status == 201 and ack["status"] == "durable"


def test_each_crop_keeps_its_own_capture_time(tmp_path):
    cs = candidates(6)
    for i, c in enumerate(cs[:5]):
        c.captured_at = 1765360800.0 + 60 * i
    manifest, parts = package.build_package(make_session(), "cam-07", "north-yard", 21, cs,
                                            started_at=1765360800.0, ended_at=1765361340.0)
    want = [f"2025-12-10T10:0{i}:00.000Z" for i in range(5)] + ["2025-12-10T10:09:00.000Z"]
    assert [e["metadata"]["captured_at"] for e in manifest["evidence"]] == want
    assert [e["captured_at"] for e in manifest["embeddings"]] == want
    ob = manifest["observation"]
    assert (ob["started_at"], ob["ended_at"], ob["observed_at"]) == (
        "2025-12-10T10:00:00.000Z", "2025-12-10T10:09:00.000Z", "2025-12-10T10:09:00.000Z")
    assert new_store(tmp_path).accept(manifest, parts)[0] == 201


def test_package_id_stable():
    a, _ = package.build_package(make_session(), "cam-07", "d", 1, candidates(6), started_at=1.0, ended_at=2.0)
    b, _ = package.build_package(make_session(), "cam-07", "d", 1, candidates(6), started_at=1.0, ended_at=2.0)
    assert a["package_id"] == b["package_id"]
    other = Session("22222222-2222-4222-8222-222222222222", "cam-07", 1e12, 60, SlotBoard(), (1, 1))
    c, _ = package.build_package(other, "cam-07", "d", 1, candidates(6), started_at=1.0, ended_at=2.0)
    assert c["package_id"] != a["package_id"]


def test_submit_multipart_and_success(make_server, tmp_path):
    manifest, parts = package.build_package(make_session(), "cam-07", "north-yard", 21, candidates(6),
                                            started_at=1765360800.0, ended_at=1765361340.0)
    store = new_store(tmp_path)
    from email import message_from_bytes

    def reply(n, method, path):
        assert (method, path) == ("POST", "/v9/packages")
        body = server.requests[-1][3]
        ctype = server.requests[-1][2]["Content-Type"]
        msg = message_from_bytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
        got = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
               for p in msg.get_payload()}
        mf = json.loads(got.pop("manifest"))
        return store.accept(mf, got)
    server = make_server(reply)
    assert server.submit(manifest, parts) == (201, True, "durable")
    assert server.submit(manifest, parts) == (200, True, "duplicate")


def test_submit_retries_then_gives_up(make_server):
    server = make_server(lambda n, m, p: (503, {"error": {"code": "busy", "retryable": True}}))
    manifest, parts = package.build_package(make_session(), "cam-07", "d", 1, candidates(6),
                                            started_at=1.0, ended_at=2.0)
    assert server.submit(manifest, parts) == (0, False, "delivery_handoff_exhausted")
    assert len(server.requests) == 6
    gaps = [b - a for a, b in zip(server.times, server.times[1:])]
    for got, want in zip(gaps, (0.25, 0.5, 1, 2, 4)):
        assert abs(got - want) <= 0.1, gaps


def test_submit_no_retry_on_invalid_or_conflict(make_server):
    server = make_server(lambda n, m, p: (409, {"error": {"code": "package_id_conflict"}}))
    manifest, parts = package.build_package(make_session(), "cam-07", "d", 1, candidates(6),
                                            started_at=1.0, ended_at=2.0)
    assert server.submit(manifest, parts) == (0, False, "delivery_handoff_exhausted")
    assert len(server.requests) == 1


def test_submit_503_not_retryable_stops(make_server):
    server = make_server(lambda n, m, p: (503, {"error": {"code": "x", "retryable": False}}))
    manifest, parts = package.build_package(make_session(), "cam-07", "d", 1, candidates(6),
                                            started_at=1.0, ended_at=2.0)
    assert server.submit(manifest, parts) == (0, False, "delivery_handoff_exhausted")
    assert len(server.requests) == 1


def test_submit_bad_ack_not_retried(make_server):
    manifest, parts = package.build_package(make_session(), "cam-07", "d", 1, candidates(6),
                                            started_at=1.0, ended_at=2.0)
    bad = {"status": "durable", "package_id": manifest["package_id"], "deployment_id": "d",
           "sequences": [{"sequence": 1, "object_type": "observation",
                          "object_id": manifest["observation"]["observation_id"]}]}
    server = make_server(lambda n, m, p: (201, bad))
    assert server.submit(manifest, parts) == (0, False, "delivery_handoff_exhausted")
    assert len(server.requests) == 1
    server2 = make_server(lambda n, m, p: (200, {}))
    assert server2.submit(manifest, parts).reason == "delivery_handoff_exhausted"


def test_preview_and_messages(make_server):
    server = make_server(lambda n, m, p: (202, {"lane": "up"}))
    lane = live.LiveLane(server.path, SESSION)
    msgs = [{"type": "enrollment_preview", "session_id": SESSION, "camera_id": "cam-07", "seq": 1,
             "captured_at": "2026-12-10T10:00:00.000Z", "jpeg": base64.b64encode(jpeg()).decode()},
            {"type": "enrollment_status", "session_id": SESSION, "camera_id": "cam-07", "seq": 2,
             "state": "capturing", "guidance": "ok", "face_box": None, "slots": []}]
    assert lane.send(msgs) is True and lane.lane_up
    method, path, _, body = server.requests[0]
    assert (method, path) == ("POST", f"/v1/enrollment/sessions/{SESSION}/messages")
    sent = json.loads(body)
    assert_live_valid(sent)
    assert sent == msgs


def test_preview_dropped_when_lane_down(make_server):
    server = make_server(lambda n, m, p: (202, {"lane": "up"}))
    lane = live.LiveLane(server.path, SESSION)
    server.close()
    msg = {"type": "enrollment_preview", "session_id": SESSION, "camera_id": "cam-07", "seq": 1,
           "captured_at": "2026-12-10T10:00:00.000Z", "jpeg": "AAAA"}
    assert lane.send([msg]) is False
    assert lane.lane_up is False
    assert lane.send([msg]) is False  # never raises


def test_lane_down_reported_by_agent(make_server):
    server = make_server(lambda n, m, p: (202, {"lane": "down"}))
    lane = live.LiveLane(server.path, SESSION)
    assert lane.send([{"type": "enrollment_command_result", "session_id": SESSION,
                       "command_id": "c1", "ok": True, "reason": ""}]) is True
    assert lane.lane_up is False


def test_commands_long_poll(make_server):
    cid = str(uuid.uuid4())
    cmds = [{"seq": 0, "type": "approve", "session_id": SESSION, "command_id": "c0", "candidate_id": cid},
            {"seq": 1, "type": "finish", "session_id": SESSION, "command_id": "c1"}]

    def reply(n, method, path):
        if n == 1:
            return 200, {"lane": "up", "commands": cmds}
        if n == 2:  # agent resends an old one plus a new one
            return 200, {"lane": "up", "commands": [cmds[1], {"seq": 2, "type": "cancel",
                                                              "session_id": SESSION, "command_id": "c2"}]}
        return 200, {"lane": "up", "commands": []}
    server = make_server(reply)
    lane = live.LiveLane(server.path, SESSION, wait=1)
    first = lane.commands()
    assert [c["seq"] for c in first] == [0, 1]
    assert_live_valid([{k: v for k, v in c.items() if k != "seq"} for c in first])
    assert [c["seq"] for c in lane.commands()] == [2]
    assert lane.commands() == []
    assert [r[1] for r in server.requests] == [
        f"/v1/enrollment/sessions/{SESSION}/commands?after=-1&wait=1",
        f"/v1/enrollment/sessions/{SESSION}/commands?after=1&wait=1",
        f"/v1/enrollment/sessions/{SESSION}/commands?after=2&wait=1"]
