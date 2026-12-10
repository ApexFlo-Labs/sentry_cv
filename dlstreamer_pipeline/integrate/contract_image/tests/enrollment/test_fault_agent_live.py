"""fault_agent live lane: logging without pictures, scripted commands, live_down, packages unchanged."""
import base64
import hashlib
import http.client
import json
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from test_contract_schemas import SCHEMAS, example, example_parts, load

AGENT = Path(__file__).resolve().parents[1] / "fault_agent.py"
SESSION = "11111111-1111-4111-8111-111111111111"
LIVE = Draft202012Validator(load("enrollment-live.schema.json"), format_checker=FormatChecker())


class Conn(http.client.HTTPConnection):
    def __init__(self, path, timeout=15):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Agent:
    def __init__(self, tmp, script=None, mode="ok"):
        self.tmp = tmp
        self.sock = str(tmp / "a.sock")
        self.live_log = tmp / "live.jsonl"
        self.mode_file = tmp / "mode"
        self.mode_file.write_text(mode)
        self.attempts = tmp / "attempts.jsonl"
        cmd = [sys.executable, str(AGENT), "--socket", self.sock, "--schemas", str(SCHEMAS), "--log", str(tmp / "p.jsonl"),
               "--status", str(tmp / "s.json"), "--mode-file", str(self.mode_file), "--attempts", str(self.attempts),
               "--live-log", str(self.live_log)]
        if script is not None:
            (tmp / "script.json").write_text(json.dumps(script))
            cmd += ["--live-script", str(tmp / "script.json")]
        self.proc = subprocess.Popen(cmd)
        for _ in range(100):
            if Path(self.sock).exists():
                break
            time.sleep(0.05)

    def request(self, method, path, body=None, headers=None):
        c = Conn(self.sock)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def post_messages(self, messages, session=SESSION):
        body = json.dumps(messages).encode()
        status, data = self.request("POST", f"/v1/enrollment/sessions/{session}/messages", body,
                                    {"Content-Type": "application/json", "Content-Length": str(len(body))})
        return status, json.loads(data)

    def commands(self, after=-1, wait=0, session=SESSION):
        status, data = self.request("GET", f"/v1/enrollment/sessions/{session}/commands?after={after}&wait={wait}")
        return status, json.loads(data)

    def log(self):
        if not self.live_log.exists():
            return []
        return [json.loads(x) for x in self.live_log.read_text().splitlines()]

    def close(self):
        self.proc.terminate()
        self.proc.wait(5)


@pytest.fixture
def make_agent(tmp_path):
    made = []

    def mk(**kw):
        a = Agent(tmp_path, **kw)
        made.append(a)
        return a
    yield mk
    for a in made:
        a.close()


def b64(raw):
    return base64.b64encode(raw).decode()


def candidate(cid=None, session=SESSION, jpeg=b"\xff\xd8candidate"):
    return {"type": "enrollment_candidate", "session_id": session, "candidate_id": cid or str(uuid.uuid4()), "slot": "front",
            "crop_jpeg": b64(jpeg), "yaw": 0, "pitch": 0, "roll": 0,
            "quality": {"score": .9, "mirror_cos": .9, "detector_confidence": .9, "sharpness": 10, "ada_norm": 1}}


def status(slots, session=SESSION, seq=1):
    return {"type": "enrollment_status", "session_id": session, "camera_id": "cam1", "seq": seq, "state": "capturing",
            "guidance": "ok", "face_box": None, "slots": slots}


def test_messages_logged_without_pictures(make_agent):
    a = make_agent()
    jpeg = b"\xff\xd8preview-bytes"
    preview = {"type": "enrollment_preview", "session_id": SESSION, "camera_id": "cam1", "seq": 1,
               "captured_at": "2026-12-10T10:00:00Z", "jpeg": b64(jpeg)}
    code, body = a.post_messages([preview, candidate(jpeg=b"crop")])
    assert (code, body) == (202, {"lane": "up"})
    recs = a.log()
    assert len(recs) == 2
    assert recs[0]["message"]["jpeg"] == {"bytes": len(jpeg), "sha256": hashlib.sha256(jpeg).hexdigest()}
    assert recs[1]["message"]["crop_jpeg"]["bytes"] == 4
    assert b64(jpeg) not in a.live_log.read_text()
    assert "invalid" not in recs[0]


def test_invalid_message_logged_still_202(make_agent):
    a = make_agent()
    code, _ = a.post_messages([{"type": "enrollment_status", "session_id": SESSION}])
    assert code == 202
    assert a.log()[0]["invalid"]


def test_script_approves_candidates(make_agent):
    a = make_agent(script=[{"when": "candidate", "send": {"type": "approve"}}])
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())
    a.post_messages([candidate(c1)])
    a.post_messages([candidate(c2)])
    code, body = a.commands()
    assert code == 200 and body["lane"] == "up"
    cmds = body["commands"]
    assert [c["seq"] for c in cmds] == [0, 1]
    assert [c["candidate_id"] for c in cmds] == [c1, c2]
    assert len({c["command_id"] for c in cmds}) == 2
    for c in cmds:
        assert c["type"] == "approve" and c["session_id"] == SESSION
        LIVE.validate({k: v for k, v in c.items() if k != "seq"})
    assert a.commands(after=0)[1]["commands"][0]["seq"] == 1
    assert a.commands(after=1)[1]["commands"] == []


def test_can_finish_fires_once(make_agent):
    a = make_agent(script=[{"when": "can_finish", "send": {"type": "finish"}}])
    five = [{"slot": s, "state": "approved"} for s in ("front", "left_30", "right_30", "left_60", "right_60")]
    a.post_messages([status(five)])
    assert a.commands()[1]["commands"] == []
    no_front = [{"slot": s, "state": "approved"} for s in ("left_30", "right_30", "left_60", "right_60", "up", "down")]
    a.post_messages([status(no_front)])
    assert a.commands()[1]["commands"] == []
    ok = five + [{"slot": "up", "state": "approved"}]
    a.post_messages([status(ok)])
    a.post_messages([status(ok, seq=2)])
    cmds = a.commands()[1]["commands"]
    assert [c["type"] for c in cmds] == ["finish"]
    LIVE.validate({k: v for k, v in cmds[0].items() if k != "seq"})


def test_after_seconds_and_long_poll(make_agent):
    a = make_agent(script=[{"when": "after_seconds", "value": 1, "send": {"type": "cancel"}}])
    a.post_messages([status([])])
    assert a.commands()[1]["commands"] == []
    t0 = time.time()
    code, body = a.commands(wait=5)
    assert code == 200 and [c["type"] for c in body["commands"]] == ["cancel"]
    assert time.time() - t0 < 4


def test_live_down_mode(make_agent):
    a = make_agent(mode="live_down")
    code, body = a.post_messages([candidate()])
    assert code == 503 and body["lane"] == "down"
    code, body = a.commands()
    assert code == 503 and body["lane"] == "down"
    assert a.log() == []


def post_package(a):
    manifest = example()
    parts = example_parts(manifest)
    boundary = "BOUNDARY"
    chunks = [f'--{boundary}\r\nContent-Disposition: form-data; name="manifest"\r\nContent-Type: application/json\r\n\r\n'.encode()
              + json.dumps(manifest).encode() + b"\r\n"]
    for name, body in parts.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
                      + body + b"\r\n")
    data = b"".join(chunks) + f"--{boundary}--\r\n".encode()
    return a.request("POST", "/v1/packages", data, {"Content-Type": f"multipart/form-data; boundary={boundary}",
                                                     "Content-Length": str(len(data))})


@pytest.mark.parametrize("mode,expected", [("ok", 201), ("429", 429), ("503", 503), ("live_down", 201)])
def test_packages_unchanged(make_agent, mode, expected):
    a = make_agent(mode=mode)
    code, _ = post_package(a)
    assert code == expected
    rec = [json.loads(x) for x in a.attempts.read_text().splitlines()][0]
    assert rec["status"] == expected and rec["mode"] == mode and rec["active"] == 1
    if expected == 201:
        assert post_package(a)[0] == 200
    assert a.request("GET", "/v1/other")[0] == 404
