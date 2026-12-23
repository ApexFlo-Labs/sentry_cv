#!/usr/bin/env python3
"""Delivery-agent stand-in with faults, for the CV-side handoff contract (delivery.cvRuntimeHandoff).

Same validation as sentry_cv's v8_capture_agent (its Store is used unchanged for accepted packages).
The mode is read from --mode-file on every request:
  ok     validate + accept (201 durable / 200 duplicate / 409 conflict, as the capture agent)
  429    {"code":"outbox_full","retryable":true}
  503    {"code":"durability_unavailable","retryable":true}
  hang   read the request, then send nothing for 40 s (client timeout is 30 s), then close
  live_down  the enrollment live routes answer 503 {"lane":"down"}; packages follow the ok path
The enrollment live lane (/v1/enrollment/sessions/<id>/messages and /commands) records every received message to --live-log
(pictures replaced by byte size, sha256 and JPEG width/height) and queues commands from --live-script rules; it never touches package state.
Every attempt is logged to --attempts (package_id, manifest/evidence hashes, mode, concurrency).
"""
import argparse
import base64
import hashlib
import json
import os
import socketserver
import struct
import sys
import threading
import time
import uuid
from urllib.parse import parse_qs, unquote, urlsplit
from email.policy import default as email_policy
from email.parser import BytesParser
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Documents/sentry_cv/scripts/isolated_validation"))
from v8_capture_agent import canonical  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "enrollment"))
from enrollment_store import EnrollmentStore  # noqa: E402
from jsonschema import Draft202012Validator, FormatChecker  # noqa: E402

LOCK = threading.Lock()
ACTIVE = [0]


class FaultHandler(socketserver.StreamRequestHandler):
    store: EnrollmentStore
    live = None
    mode_file: Path
    attempts: Path
    save_faces = None
    save_clips = None
    save_evidence = None
    observations = None

    def handle(self):
        # D3 counts requests the CV still has open (2026-12-09): a request stops counting when its reply starts (the client
        # may send the next one as soon as it reads it) or, for "hang", when the client's 30 s timeout has passed (it has
        # given up and retries). Before, both were still counted, so 4 real + 4 abandoned requests read as 8.
        self._released = False
        with LOCK:
            ACTIVE[0] += 1
            active = ACTIVE[0]
        try:
            self._handle(active)
        finally:
            self._release()

    def _release(self):
        if not self._released:
            self._released = True
            with LOCK:
                ACTIVE[0] -= 1

    def _handle(self, active):
        request = self.rfile.readline().decode("ascii", "replace").strip().split()
        headers = {}
        while True:
            line = self.rfile.readline()
            if line in {b"\r\n", b"\n", b""}:
                break
            k, v = line.decode("latin-1").split(":", 1)
            headers[k.lower()] = v.strip()
        if len(request) > 1 and request[1].startswith("/v1/enrollment/sessions/"):
            self._release()  # live long polls must not count as open package requests (D3)
            body = self.rfile.read(int(headers.get("content-length", 0)))
            self._live(request[0], request[1], body)
            return
        if request[:2] == ["GET", "/v9/enrollment/live"]:
            self._release()
            self._websocket(headers)
            return
        if request[:2] not in (["POST", "/v1/packages"], ["POST", "/v9/packages"]):
            self._send(404, {"error": {"code": "not_found", "message": "not found", "retryable": False}})
            return
        body = self.rfile.read(int(headers["content-length"]))
        received = time.monotonic()
        message = BytesParser(policy=email_policy).parsebytes(
            f"Content-Type: {headers['content-type']}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body)
        parts = {}
        for part in message.iter_parts():
            parts[part.get_param("name", header="content-disposition")] = part.get_payload(decode=True)
        manifest_bytes = parts.pop("manifest")
        manifest = json.loads(manifest_bytes)
        try:
            mode = self.mode_file.read_text().strip()
        except OSError:
            mode = "ok"
        record = {"t": time.time(), "mono": received, "mode": mode, "active": active,
                  "package_id": manifest.get("package_id"),
                  "event_type": (manifest.get("observation") or {}).get("event_type"),
                  **{k: (manifest.get("observation") or {})[k] for k in ("role", "role_confidence", "fall_type", "severity",
                     "bed_context", "evidence_status", "down_seconds") if k in (manifest.get("observation") or {})},  # V9-hos
                  "camera_id": (manifest.get("observation") or {}).get("camera_id"),
                  "manifest_sha": hashlib.sha256(canonical(manifest)).hexdigest(),
                  "evidence_sha": hashlib.sha256(b"".join(n.encode() + b"\0" + parts[n] for n in sorted(parts))).hexdigest()}
        if mode == "429":
            status, payload = 429, {"error": {"code": "outbox_full", "message": "outbox full", "retryable": True}}
        elif mode == "503":
            status, payload = 503, {"error": {"code": "durability_unavailable", "message": "unavailable", "retryable": True}}
        elif mode == "hang":
            record["status"] = "hang"
            self._log(record)
            time.sleep(30)  # the client's timeout: it has given up on this request now
            self._release()
            time.sleep(10)
            return
        else:
            try:
                status, payload = self.store.accept(manifest, parts, received_mono=received)
            except Exception as exc:  # noqa: BLE001
                record["invalid"] = type(exc).__name__
                status, payload = 400, {"error": {"code": "invalid_package", "message": "package validation failed",
                                                  "retryable": False}}
        record["status"] = status
        self._log(record)
        if self.observations and status == 201:
            with LOCK, self.observations.open("a") as f:
                f.write(json.dumps(manifest["observation"]) + "\n")
        if self.save_faces and status in (200, 201):
            evidence = {e["metadata"]["evidence_id"]: e for e in manifest.get("evidence") or []}
            for emb in manifest.get("embeddings") or []:
                if emb.get("kind") == "face" and emb.get("evidence_id") in evidence:
                    ev = evidence[emb["evidence_id"]]
                    stem = self.save_faces / emb["embedding_id"]
                    stem.with_suffix(".jpg").write_bytes(parts[ev["part_name"]])
                    stem.with_suffix(".json").write_text(json.dumps({"embedding": emb, "evidence": ev["metadata"]}))
        if self.save_clips and status in (200, 201):
            for ev in manifest.get("evidence") or []:
                if ev["metadata"].get("evidence_type") == "clip":
                    (self.save_clips / (manifest["observation"]["observation_id"] + ".mp4")).write_bytes(parts[ev["part_name"]])
        if self.save_evidence and status in (200, 201):  # every picture/clip as sent: <dir>/<observation_id>/<evidence_id>.<ext>
            d = self.save_evidence / manifest["observation"]["observation_id"]
            d.mkdir(exist_ok=True)
            for ev in manifest.get("evidence") or []:
                ext = {"image/jpeg": ".jpg", "image/png": ".png", "video/mp4": ".mp4"}.get(ev["metadata"].get("content_type"), ".bin")
                (d / (ev["metadata"]["evidence_id"] + ext)).write_bytes(parts[ev["part_name"]])
                (d / (ev["metadata"]["evidence_id"] + ".json")).write_text(json.dumps(ev["metadata"]))
        self._send(status, payload)

    def _live(self, method, target, body):
        try:
            mode = self.mode_file.read_text().strip()
        except OSError:
            mode = "ok"
        url = urlsplit(target)
        parts = url.path.split("/")  # "", v1, enrollment, sessions, <id>, messages|commands
        if mode == "live_down" and len(parts) == 6:
            self._send(503, {"lane": "down", "error": {"code": "live_lane_down", "message": "live lane down", "retryable": True}})
        elif self.live is None or len(parts) != 6:
            self._send(404, {"error": {"code": "not_found", "message": "not found", "retryable": False}})
        elif method == "POST" and parts[5] == "messages":
            try:
                messages = json.loads(body)
            except ValueError:
                messages = None
            if not isinstance(messages, list):
                self._send(400, {"lane": "up", "error": {"code": "invalid_body", "message": "expected a JSON list",
                                                         "retryable": False}})
                return
            self.live.receive(unquote(parts[4]), messages)
            self._send(202, {"lane": "up"})
        elif method == "GET" and parts[5] == "commands":
            q = parse_qs(url.query)
            try:
                after, wait = int(q.get("after", ["-1"])[0]), min(float(q.get("wait", ["0"])[0]), 60)
            except ValueError:
                after, wait = -1, 0
            self._send(200, {"lane": "up", "commands": self.live.commands(unquote(parts[4]), after, wait)})
        else:
            self._send(404, {"error": {"code": "not_found", "message": "not found", "retryable": False}})

    def _websocket(self, headers):
        """V9 fake relay. Only test commands and metadata are retained."""
        key = headers.get("sec-websocket-key")
        if self.mode_file.read_text().strip() == "live_down":
            self._send(503, {"lane": "down"})
            return
        if self.live is None or not key or headers.get("upgrade", "").lower() != "websocket":
            self._send(400, {"lane": "down"})
            return
        accept = base64.b64encode(hashlib.sha1(
            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()).decode()
        self.wfile.write(f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                         f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode("ascii"))
        after, session_id = -1, None
        try:
            while packed := self.rfile.read(2):
                flags, length = packed
                if not flags & 0x80 or not length & 0x80:
                    return
                length &= 0x7f
                if length in (126, 127):
                    length = int.from_bytes(self.rfile.read(2 if length == 126 else 8), "big")
                if length > 2 * 1024 * 1024:
                    return
                mask, raw = self.rfile.read(4), self.rfile.read(length)
                if len(mask) != 4 or len(raw) != length:
                    return
                payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(raw))
                opcode = flags & 0x0f
                if opcode == 8:
                    self._ws_send(8, payload)
                    return
                if opcode == 9:
                    self._ws_send(10, payload)
                    continue
                if opcode != 1:
                    continue
                message = json.loads(payload)
                session_id = session_id or message["session_id"]
                if message["session_id"] != session_id:
                    return
                self.live.receive(session_id, [message])
                for command in self.live.commands(session_id, after, 0):
                    after = command["seq"]
                    self._ws_send(1, canonical({k: v for k, v in command.items() if k != "seq"}))
        except (OSError, ValueError, KeyError, TypeError):
            return

    def _ws_send(self, opcode, payload):
        size = len(payload)
        header = bytes((size,)) if size < 126 else (
            b"\x7e" + struct.pack("!H", size) if size <= 65535 else b"\x7f" + struct.pack("!Q", size))
        self.wfile.write(bytes((0x80 | opcode,)) + header + payload)

    def _log(self, record):
        with LOCK, self.attempts.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def _send(self, status, payload):
        reason = {200: "OK", 201: "Created", 400: "Bad Request", 404: "Not Found", 409: "Conflict",
                  202: "Accepted", 429: "Too Many Requests", 503: "Service Unavailable"}.get(status, "Error")
        body = canonical(payload)
        self._release()
        try:
            self.wfile.write(f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                             f"Connection: close\r\n\r\n".encode() + body)
        except OSError:
            pass


def _jpeg_size(data):
    """(width, height) from a JPEG frame header, or None."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


def can_finish(slots):
    """Finishing is allowed with at least 6 approved crops, one of them front."""
    approved = [slot["slot"] for slot in slots
                for candidate in slot.get("candidates", [slot]) if candidate.get("state") == "approved"]
    return len(approved) >= 6 and "front" in approved


class LiveLane:
    """Enrollment live lane stand-in: records messages, queues scripted commands per session."""

    def __init__(self, schema_path, log_path, script):
        self.validator = Draft202012Validator(json.loads(schema_path.read_text()), format_checker=FormatChecker())
        self.log_path = log_path
        self.script = script or []
        self.cond = threading.Condition()
        self.sessions = {}  # id -> {"cmds": [...], "fired": set of rule indexes, "first": bool}

    @staticmethod
    def _picture(value):
        try:
            raw = base64.b64decode(value.replace("-", "+").replace("_", "/") + "=" * (-len(value) % 4))
        except (ValueError, AttributeError, TypeError):
            raw = str(value).encode()
        out = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        size = _jpeg_size(raw)
        if size:  # picture size only (for preview size checks); never the picture
            out["width"], out["height"] = size
        return out

    def _record(self, message, invalid):
        shown = dict(message) if isinstance(message, dict) else {"raw_type": type(message).__name__}
        for key in ("jpeg", "crop_jpeg"):
            if key in shown:
                shown[key] = self._picture(shown[key])
        record = {"t": time.time(), "message": shown}
        if invalid:
            record["invalid"] = invalid
        if self.log_path:
            with LOCK, self.log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

    def receive(self, session, messages):
        for message in messages:
            error = next(iter(self.validator.iter_errors(message)), None)
            reason = None
            if error is not None:
                reason = (error.message[:200] if len(error.message) <= 200 else error.message[:197] + "...")
            self._record(message, reason)
            if reason is None:
                self._fire(session, message)

    def _fire(self, session, message):
        with self.cond:
            state = self.sessions.setdefault(session, {"cmds": [], "fired": set(), "first": False})
            if not state["first"]:
                state["first"] = True
                for i, rule in enumerate(self.script):
                    if rule.get("when") == "after_seconds" and rule.get("session_id", session) == session:
                        timer = threading.Timer(float(rule.get("value", 0)), self._timed, (session, i))
                        timer.daemon = True
                        timer.start()
            for i, rule in enumerate(self.script):
                if rule.get("session_id", session) != session:
                    continue
                when = rule.get("when")
                if when == "candidate" and message["type"] == "enrollment_candidate":
                    self._queue(state, session, rule, candidate_id=message["candidate_id"])
                elif (when == "can_finish" and message["type"] == "enrollment_status" and i not in state["fired"]
                      and can_finish(message["slots"])):
                    state["fired"].add(i)
                    self._queue(state, session, rule)

    def _timed(self, session, index):
        with self.cond:
            state = self.sessions[session]
            if index not in state["fired"]:
                state["fired"].add(index)
                self._queue(state, session, self.script[index])

    def _queue(self, state, session, rule, candidate_id=None):
        command = dict(rule["send"])
        command.update(session_id=session, command_id=str(uuid.uuid4()))
        if candidate_id and command.get("type") in ("approve", "reject"):
            command["candidate_id"] = candidate_id
        self.validator.validate(command)
        state["cmds"].append({"seq": len(state["cmds"]), **command})
        self.cond.notify_all()

    def commands(self, session, after, wait):
        deadline = time.monotonic() + wait
        with self.cond:
            while True:
                cmds = [c for c in self.sessions.get(session, {"cmds": []})["cmds"] if c["seq"] > after]
                left = deadline - time.monotonic()
                if cmds or left <= 0:
                    return cmds
                self.cond.wait(left)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--schemas", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--mode-file", type=Path, required=True)
    p.add_argument("--attempts", type=Path, required=True)
    p.add_argument("--save-faces", type=Path)
    p.add_argument("--observations", type=Path)
    p.add_argument("--save-clips", type=Path)  # scene-window clips for viewing in tests: <observation_id>.mp4
    p.add_argument("--save-evidence", type=Path)  # every evidence part (proof videos): <observation_id>/<evidence_id>.<ext>
    p.add_argument("--live-log", type=Path)  # every received live message as JSONL, pictures as size + sha256
    p.add_argument("--live-script", type=Path)  # JSON list of {"when": candidate|can_finish|after_seconds, "value"?, "send": {command}}
    a = p.parse_args()
    if a.save_faces:
        a.save_faces.mkdir(parents=True, exist_ok=True)
    FaultHandler.save_faces = a.save_faces
    if a.save_clips:
        a.save_clips.mkdir(parents=True, exist_ok=True)
    FaultHandler.save_clips = a.save_clips
    if a.save_evidence:
        a.save_evidence.mkdir(parents=True, exist_ok=True)
    FaultHandler.save_evidence = a.save_evidence
    FaultHandler.observations = a.observations
    a.socket.unlink(missing_ok=True)
    FaultHandler.live = LiveLane(a.schemas / "enrollment-live.schema.json", a.live_log,
                                 json.loads(a.live_script.read_text()) if a.live_script else None)
    FaultHandler.store = EnrollmentStore(a.schemas, a.log, a.status, None, 0, 0)
    FaultHandler.mode_file, FaultHandler.attempts = a.mode_file, a.attempts
    socketserver.ThreadingUnixStreamServer.daemon_threads = True
    with socketserver.ThreadingUnixStreamServer(str(a.socket), FaultHandler) as server:
        os.chmod(a.socket, 0o666)
        server.serve_forever()


if __name__ == "__main__":
    main()
