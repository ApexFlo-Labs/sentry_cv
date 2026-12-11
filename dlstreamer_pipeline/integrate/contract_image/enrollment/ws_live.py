"""V9 enrollment WebSocket client for the delivery agent's local Unix socket."""

import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time
from collections import deque

MAX_MESSAGE_BYTES = 2 << 20
MAX_JPEG_BYTES = 1 << 20
MAX_PENDING_COMMANDS = 32
MAX_PENDING_BYTES = MAX_MESSAGE_BYTES
MAX_UPGRADE_BYTES = 16 << 10
IO_TIMEOUT = 1.0
UPGRADE_TIMEOUT = 2.0
RETRY_DELAY = 0.25

_ROUTE = "/v9/enrollment/live"
_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_COMMANDS = ("approve", "reject", "finish", "cancel")


class _ProtocolError(Exception):
    def __init__(self, code):
        self.code = code


class _Reader:
    def __init__(self, sock):
        self.sock = sock
        self.buffer = bytearray()

    def upgrade(self):
        key = base64.b64encode(os.urandom(16))
        expected = base64.b64encode(hashlib.sha1(key + _GUID).digest())
        self.sock.sendall(
            f"GET {_ROUTE} HTTP/1.1\r\n".encode("ascii")
            + b"Host: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            + b"Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: " + key + b"\r\n\r\n"
        )
        deadline = time.monotonic() + UPGRADE_TIMEOUT
        while b"\r\n\r\n" not in self.buffer:
            if len(self.buffer) >= MAX_UPGRADE_BYTES or time.monotonic() >= deadline:
                raise ValueError("incomplete WebSocket upgrade")
            self.buffer.extend(self._recv(4096))
        end = self.buffer.index(b"\r\n\r\n") + 4
        if end > MAX_UPGRADE_BYTES:
            raise ValueError("oversized WebSocket upgrade")
        status, *lines = self.buffer[:end - 4].split(b"\r\n")
        del self.buffer[:end]
        headers = {}
        for line in lines:
            name, value = line.split(b":", 1)
            headers.setdefault(bytes(name).lower(), []).append(bytes(value).strip())

        def has_token(name, token):
            return any(part.strip().lower() == token
                       for value in headers.get(name, []) for part in value.split(b","))

        if (status.split(b" ", 2)[:2] != [b"HTTP/1.1", b"101"]
                or not has_token(b"upgrade", b"websocket")
                or not has_token(b"connection", b"upgrade")
                or headers.get(b"sec-websocket-accept") != [expected]
                or b"sec-websocket-extensions" in headers
                or b"sec-websocket-protocol" in headers):
            raise ValueError("invalid WebSocket upgrade")

    def _recv(self, size):
        data = self.sock.recv(size)
        if not data:
            raise EOFError
        return data

    def read(self, size, idle=False):
        while len(self.buffer) < size:
            try:
                self.buffer.extend(self._recv(min(size - len(self.buffer), 65536)))
            except socket.timeout:
                if not idle or self.buffer:
                    raise
        data = self.buffer[:size]
        del self.buffer[:size]
        return data

    def header(self):
        first, second = self.read(2, idle=True)
        final, opcode = bool(first & 0x80), first & 0x0F
        size = second & 0x7F
        if first & 0x70 or second & 0x80 or opcode not in (0, 1, 2, 8, 9, 10):
            raise _ProtocolError(1002)
        if opcode >= 8 and (not final or size > 125):
            raise _ProtocolError(1002)
        if size >= 126:
            width, minimum = (2, 126) if size == 126 else (8, 65536)
            size = int.from_bytes(self.read(width), "big")
            if size < minimum or size >= (1 << 63):
                raise _ProtocolError(1002)
        return final, opcode, size


def _client_frame(opcode, payload):
    size = len(payload)
    if size < 126:
        length = bytes([0x80 | size])
    elif size < 65536:
        length = b"\xfe" + struct.pack("!H", size)
    else:
        length = b"\xff" + struct.pack("!Q", size)
    mask = os.urandom(4)
    masked = bytearray(size)
    for offset, key in enumerate(mask):
        table = bytes(value ^ key for value in range(256))
        masked[offset::4] = payload[offset::4].translate(table)
    return bytes([0x80 | opcode]) + length + mask + masked


def _valid_jpegs(message):
    for field in ("jpeg", "crop_jpeg"):
        if field not in message:
            continue
        encoded = message[field]
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_JPEG_BYTES + 2) // 3):
            return False
        try:
            if len(base64.b64decode(encoded, validate=True)) > MAX_JPEG_BYTES:
                return False
        except ValueError:
            return False
    return True


def _json_payload(message):
    payload = bytearray()
    for chunk in json.JSONEncoder(separators=(",", ":"), allow_nan=False).iterencode(message):
        if len(payload) + len(chunk) > MAX_MESSAGE_BYTES:
            raise ValueError("oversized enrollment message")
        payload.extend(chunk.encode("ascii"))
    return payload


def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _validate_close(payload):
    if len(payload) == 1:
        raise _ProtocolError(1002)
    if payload:
        code = int.from_bytes(payload[:2], "big")
        if code not in (1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014) and not (
            3000 <= code <= 4999
        ):
            raise _ProtocolError(1002)
        try:
            payload[2:].decode("utf-8")
        except UnicodeError:
            raise _ProtocolError(1007) from None


class LiveLane:
    """Read and reconnect in the background. Writes are synchronous and best effort."""

    def __init__(self, path, session_id, wait=10):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("a session ID is required")
        self.session_id = session_id
        self.wait = wait
        self._path = os.fspath(path)
        self._state = threading.Condition()
        self._writer = threading.Lock()
        self._stop = threading.Event()
        self._socket = None
        self._up = False
        self._generation = 0
        self._pending = deque()
        self._pending_bytes = 0
        self._reader = threading.Thread(target=self._run, name="enrollment-ws", daemon=True)
        self._reader.start()

    @property
    def lane_up(self):
        with self._state:
            return self._up and not self._stop.is_set()

    @property
    def generation(self):
        with self._state:
            return self._generation

    def send(self, messages) -> bool:
        """Send one text frame per message. False may follow a partial batch."""
        with self._state:
            sock = self._socket if self._up and not self._stop.is_set() else None
        if sock is None:
            return False
        for message in messages:
            if (not isinstance(message, dict) or message.get("session_id") != self.session_id
                    or not isinstance(message.get("type"), str) or not message["type"]
                    or not _valid_jpegs(message)):
                return False
            try:
                payload = _json_payload(message)
            except (TypeError, ValueError, RecursionError):
                return False
            if not self._write(sock, 1, payload):
                return False
        return True

    def commands(self) -> list:
        """Wait up to wait seconds and drain the bounded session command buffer."""
        with self._state:
            self._state.wait_for(lambda: self._pending or self._stop.is_set(), self.wait)
            commands = list(self._pending)
            self._pending.clear()
            self._pending_bytes = 0
            return commands

    def close(self):
        """Stop reconnecting, release the socket and wake command waiters."""
        self._stop.set()
        with self._state:
            sock = self._socket
            self._pending.clear()
            self._pending_bytes = 0
            self._state.notify_all()
        if sock is not None:
            self._end(sock, struct.pack("!H", 1000))
        self._reader.join()

    def _drop(self, sock):
        with self._state:
            if self._socket is sock:
                self._socket = None
                self._up = False
                self._state.notify_all()
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _write(self, sock, opcode, payload):
        frame = _client_frame(opcode, payload)
        with self._writer:
            with self._state:
                if self._socket is not sock or not self._up or (opcode != 8 and self._stop.is_set()):
                    return False
                if opcode == 8:
                    self._up = False
            try:
                sock.sendall(frame)
            except OSError:
                self._drop(sock)
                return False
        return True

    def _end(self, sock, payload):
        self._write(sock, 8, payload)
        self._drop(sock)

    def _run(self):
        while not self._stop.is_set():
            try:
                self._connect_once()
            except (OSError, EOFError, ValueError):
                pass
            self._stop.wait(RETRY_DELAY)

    def _connect_once(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(IO_TIMEOUT)
            with self._state:
                if self._stop.is_set():
                    return
                self._socket = sock
            sock.connect(self._path)
            if self._stop.is_set():
                return
            reader = _Reader(sock)
            reader.upgrade()
            with self._state:
                if self._stop.is_set():
                    return
                self._generation += 1
                self._up = True
            self._receive(sock, reader)
        except _ProtocolError as exc:
            self._end(sock, struct.pack("!H", exc.code))
        finally:
            self._drop(sock)
            # Shutdown wakes an in-flight send before this descriptor can be reused.
            with self._writer:
                sock.close()

    def _receive(self, sock, reader):
        fragments = None
        while not self._stop.is_set():
            final, opcode, size = reader.header()
            if opcode >= 8:
                payload = reader.read(size)
                if opcode == 8:
                    _validate_close(payload)
                    self._end(sock, payload)
                    return
                if opcode == 9 and not self._write(sock, 10, payload):
                    return
                continue
            if (opcode == 0) != (fragments is not None):
                raise _ProtocolError(1002)
            if opcode == 2:
                raise _ProtocolError(1003)
            if fragments is None:
                fragments = bytearray()
            if len(fragments) + size > MAX_MESSAGE_BYTES:
                raise _ProtocolError(1009)
            fragments.extend(reader.read(size))
            if final:
                self._command(fragments)
                fragments = None

    def _command(self, payload):
        try:
            message = json.loads(payload.decode("utf-8"), parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise _ProtocolError(1007) from None
        if (not isinstance(message, dict) or message.get("session_id") != self.session_id
                or message.get("type") not in _COMMANDS):
            return
        required = ("command_id", "candidate_id") if message["type"] in ("approve", "reject") else ("command_id",)
        if any(not isinstance(message.get(field), str) or not message[field] for field in required):
            return
        if not _valid_jpegs(message):
            raise _ProtocolError(1008)
        with self._state:
            if self._stop.is_set():
                return
            if (len(self._pending) >= MAX_PENDING_COMMANDS
                    or self._pending_bytes + len(payload) > MAX_PENDING_BYTES):
                raise _ProtocolError(1008)
            self._pending.append(message)
            self._pending_bytes += len(payload)
            self._state.notify_all()
