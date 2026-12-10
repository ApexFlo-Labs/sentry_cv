"""Enrollment live lane client: plain HTTP/1.1 over the delivery agent's Unix socket.

Best effort: messages are never stored and a failed send is dropped, never retried.
Independent of the live pipeline; the multipart/HTTP code is a separate copy.
"""
import http.client
import json
import os
import socket
from urllib.parse import quote

SEND_TIMEOUT = 2.0
MAX_BODY = 1 << 20


class _UnixConn(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def socket_path():
    return os.environ.get("SENTINEL_DELIVERY_AGENT_SOCKET", "/run/sentinel-delivery/agent.sock")


class LiveLane:
    def __init__(self, socket_path, session_id, wait=10):
        self.socket_path = socket_path
        self.session_id = session_id
        self.wait = wait
        self.after = -1
        self.lane_up = False

    def _base(self):
        return f"/v1/enrollment/sessions/{quote(self.session_id, safe='')}"

    def send(self, messages) -> bool:
        """POST the messages; False (and lane_up False) on any failure. Never retries."""
        try:
            body = json.dumps(messages, separators=(",", ":")).encode()
            if len(body) > MAX_BODY:
                return False
            conn = _UnixConn(self.socket_path, SEND_TIMEOUT)
            try:
                conn.request("POST", self._base() + "/messages", body=body, headers={
                    "Content-Type": "application/json", "Content-Length": str(len(body))})
                resp = conn.getresponse()
                data = resp.read()
            finally:
                conn.close()
            if resp.status != 202:
                self.lane_up = False
                return False
            self.lane_up = json.loads(data or b"{}").get("lane") == "up"
            return True
        except (OSError, http.client.HTTPException, ValueError):
            self.lane_up = False
            return False

    def commands(self) -> list:
        """Long poll for commands after the last seen seq; [] on failure or timeout."""
        try:
            conn = _UnixConn(self.socket_path, self.wait + 5)
            try:
                conn.request("GET", f"{self._base()}/commands?after={self.after}&wait={self.wait}")
                resp = conn.getresponse()
                data = resp.read()
            finally:
                conn.close()
            if resp.status != 200:
                self.lane_up = False
                return []
            payload = json.loads(data)
            self.lane_up = payload.get("lane") == "up"
            out = []
            for cmd in payload.get("commands", []):
                seq = cmd.get("seq")
                if isinstance(seq, int) and seq > self.after:
                    out.append(cmd)
                    self.after = seq
            return out
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            self.lane_up = False
            return []
