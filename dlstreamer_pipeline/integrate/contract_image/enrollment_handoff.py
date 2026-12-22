"""Private, in-memory IPC from the enrollment process to the shared CV scheduler."""

import hashlib
import json
import os
import socket
import socketserver
import struct
import threading
from pathlib import Path

MAX_MANIFEST_BYTES = 1 << 20
MAX_CROP_BYTES = 1 << 20
MAX_CROPS = 9
REPLY_TIMEOUT = 240.0  # Includes time for the scheduler to return its delivery timeout.


def socket_path():
    return os.environ.get("ENROLL_HANDOFF_SOCKET", "/tmp/sentinel/generated/enrollment-handoff.sock")


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def submit(manifest, parts):
    """Submit once locally. The deployment scheduler owns all agent requests and retries."""
    raw = _encode(manifest)
    if len(raw) > MAX_MANIFEST_BYTES:
        return {"status": 0, "ok": False, "reason": "request_too_large"}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(10)
            conn.connect(socket_path())
            conn.sendall(struct.pack("!I", len(raw)))
            conn.sendall(raw)
            for item in manifest["evidence"]:
                conn.sendall(parts[item["part_name"]])
            conn.settimeout(REPLY_TIMEOUT)
            with conn.makefile("rb") as response:
                line = response.readline(4096)
            return json.loads(line)
    except TimeoutError:
        return {"status": 0, "ok": False, "reason": "delivery_handoff_timeout"}
    except (OSError, ValueError):
        return {"status": 0, "ok": False, "reason": "scheduler_unavailable"}


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("incomplete enrollment package")
    return data


class _Handler(socketserver.StreamRequestHandler):
    timeout = 10

    def handle(self):
        try:
            size, = struct.unpack("!I", _read_exact(self.rfile, 4))
            if not 0 < size <= MAX_MANIFEST_BYTES:
                raise ValueError("invalid manifest length")
            manifest = json.loads(_read_exact(self.rfile, size))
            if (manifest["protocol_version"] != "9.0"
                    or manifest["observation"]["event_type"] != "face_enrollment"
                    or not 6 <= len(manifest["evidence"]) <= MAX_CROPS):
                raise ValueError("invalid enrollment manifest")
            seen = set()
            parts = []
            for item in manifest["evidence"]:
                name = item["part_name"]
                metadata = item["metadata"]
                size = metadata["size_bytes"]
                if name in seen or not 0 < size <= MAX_CROP_BYTES:
                    raise ValueError("invalid evidence part")
                seen.add(name)
                body = _read_exact(self.rfile, size)
                if metadata["sha256"] != "sha256:" + hashlib.sha256(body).hexdigest():
                    raise ValueError("evidence digest mismatch")
                parts.append((name, body))
            result = self.server.scheduler.submit_enrollment(manifest, parts)
        except (OSError, KeyError, TypeError, ValueError):
            result = {"status": 0, "ok": False, "reason": "invalid_local_package"}
        try:
            self.wfile.write(_encode(result) + b"\n")
        except OSError:
            pass  # The process may have stopped while waiting for an agent response.


class EnrollmentHandoffServer:
    def __init__(self, scheduler):
        self.path = Path(socket_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)  # Previous engine instance has stopped before the new one starts.
        self.server = socketserver.UnixStreamServer(str(self.path), _Handler)
        os.chmod(self.path, 0o600)
        self.server.scheduler = scheduler
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True, name="enrollment-handoff")
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.path.unlink(missing_ok=True)
