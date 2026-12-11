"""Device-free coverage of the V9 delivery-agent wire boundary."""

import base64
import hashlib
import json
import socket
import struct
import threading
import time

import pytest

from enrollment import ws_live

SESSION = "session/with space"


def read_exact(peer, size):
    data = bytearray()
    while len(data) < size:
        chunk = peer.recv(size - len(data))
        assert chunk, "unexpected EOF"
        data.extend(chunk)
    return bytes(data)


def client_frame(peer):
    first, second = read_exact(peer, 2)
    assert first & 0xF0 == 0x80
    assert second & 0x80, "client frames must be masked"
    size = second & 0x7F
    if size in (126, 127):
        size = int.from_bytes(read_exact(peer, 2 if size == 126 else 8), "big")
    mask = read_exact(peer, 4)
    data = read_exact(peer, size)
    return first & 0x0F, bytes(value ^ mask[i % 4] for i, value in enumerate(data))


def server_header(opcode, size, final=True):
    first = opcode | (0x80 if final else 0)
    if size < 126:
        return bytes([first, size])
    if size < 65536:
        return bytes([first, 126]) + struct.pack("!H", size)
    return bytes([first, 127]) + struct.pack("!Q", size)


def server_frame(opcode, payload, final=True):
    return server_header(opcode, len(payload), final) + payload


def command(command_id="c1", **fields):
    return {"type": "finish", "session_id": SESSION, "command_id": command_id, **fields}


def command_frame(message):
    return server_frame(1, json.dumps(message).encode())


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for lane state"
        time.sleep(0.005)


class Agent:
    def __init__(self, path):
        self.path = str(path)
        self.listener = None
        self.peers = []

    def start(self):
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.settimeout(3)
        self.listener.bind(self.path)
        self.listener.listen()

    def accept(self, *, trailing=b"", invalid=None, split=False):
        peer, _ = self.listener.accept()
        self.peers.append(peer)
        peer.settimeout(3)
        request = bytearray()
        while not request.endswith(b"\r\n\r\n"):
            request.extend(read_exact(peer, 1))
        line, *headers = request.decode("ascii").splitlines()[:-1]
        assert line == "GET /v9/enrollment/live HTTP/1.1"
        headers = dict(field.split(": ", 1) for field in headers)
        assert headers["Host"] == "localhost"
        assert headers["Connection"].lower() == "upgrade"
        assert headers["Upgrade"].lower() == "websocket"
        assert headers["Sec-WebSocket-Version"] == "13"
        assert len(base64.b64decode(headers["Sec-WebSocket-Key"], validate=True)) == 16
        key = headers["Sec-WebSocket-Key"].encode()
        accept = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
        status = b"HTTP/1.1 101 Switching Protocols"
        connection = b"Connection: keep-alive, UpGrAdE"
        if invalid == "accept":
            accept = base64.b64encode(b"invalid accept value")
        if invalid == "status":
            status = b"HTTP/1.1 200 OK"
        if invalid == "connection":
            connection = b"Connection: keep-alive"
        response = (status + b"\r\nUpgrade: WebSocket\r\n" + connection
                    + b"\r\nSec-WebSocket-Accept: " + accept + b"\r\n\r\n")
        if split:
            peer.sendall(response[:19])
            time.sleep(0.01)
            response = response[19:]
        peer.sendall(response + trailing)
        return peer

    def close(self):
        for peer in self.peers:
            peer.close()
        if self.listener is not None:
            self.listener.close()


@pytest.fixture
def link(tmp_path):
    agent = Agent(tmp_path / "ws.sock")
    lanes = []

    def start_lane(*, listening=True, wait=0.2):
        if listening:
            agent.start()
        lane = ws_live.LiveLane(agent.path, SESSION, wait=wait)
        lanes.append(lane)
        return lane

    yield agent, start_lane
    for lane in lanes:
        lane.close()
    agent.close()


def test_upgrade_and_separate_masked_frames(link):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept(split=True, trailing=command_frame(command()))
    assert lane.commands() == [command()]
    assert lane.lane_up and lane.generation == 1
    first = {"type": "enrollment_status", "session_id": SESSION, "guidance": "ok"}
    second = {"type": "enrollment_command_result", "session_id": SESSION, "reason": "x" * 150}
    assert lane.send([first, second])
    for message in (first, second):
        opcode, payload = client_frame(peer)
        assert opcode == 1
        assert json.loads(payload) == message


@pytest.mark.parametrize("invalid", ["status", "accept", "connection"])
def test_invalid_upgrade_does_not_publish_generation(link, invalid):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept(invalid=invalid)
    assert peer.recv(1) == b""
    assert not lane.lane_up
    assert lane.generation == 0
    assert not lane.send([{"type": "enrollment_status", "session_id": SESSION}])
    agent.accept(trailing=command_frame(command()))
    assert lane.commands() == [command()]
    assert lane.generation == 1


def test_partial_fragment_with_ping_while_capture_sends(link):
    agent, start_lane = link
    lane = start_lane(wait=0.05)
    peer = agent.accept()
    wait_until(lambda: lane.lane_up)
    data = json.dumps(command("fragmented", extra="é"), ensure_ascii=False).encode()
    split = data.index("é".encode()) + 1
    first = server_frame(1, data[:split], final=False)
    peer.sendall(first[:1])
    assert lane.commands() == []
    peer.sendall(first[1:7])
    assert lane.commands() == []
    outgoing = {"type": "enrollment_status", "session_id": SESSION}
    sent = []
    capture = threading.Thread(target=lambda: sent.append(lane.send([outgoing])))
    capture.start()
    peer.sendall(first[7:] + server_frame(9, b"keepalive"))
    frames = dict([client_frame(peer), client_frame(peer)])
    capture.join(timeout=3)
    assert sent == [True]
    assert frames[10] == b"keepalive"
    assert json.loads(frames[1]) == outgoing
    peer.sendall(server_frame(0, data[split:]))
    assert lane.commands() == [command("fragmented", extra="é")]


def test_command_validation_and_session_matching(link):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept()
    valid = command("ok", type="approve", candidate_id="candidate")
    peer.sendall(b"".join(map(command_frame, [
        command("foreign", session_id="other"),
        command("wrong-type", type=["approve"]),
        command("missing-candidate", type="reject"),
        command("", type="cancel"),
        valid,
        valid,
    ])) + server_frame(9, b"drain"))
    assert client_frame(peer) == (10, b"drain")
    assert lane.commands() == [valid, valid]
    assert not lane.send([{"type": "enrollment_status", "session_id": "other"}])
    assert lane.lane_up


def test_outbound_json_and_decoded_jpeg_limits(link):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept()
    wait_until(lambda: lane.lane_up)
    status = {"type": "enrollment_status", "session_id": SESSION, "extra": ""}
    budget = ws_live.MAX_MESSAGE_BYTES - len(json.dumps(status, separators=(",", ":")))
    assert not lane.send([dict(status, extra="x" * (budget + 1))])
    image = {"type": "enrollment_candidate", "session_id": SESSION}
    for field in ("jpeg", "crop_jpeg"):
        assert not lane.send([dict(image, **{field: "invalid base64!"})])
        too_large = base64.b64encode(b"x" * (ws_live.MAX_JPEG_BYTES + 1)).decode()
        assert not lane.send([dict(image, **{field: too_large})])
    boundary_jpeg = base64.b64encode(b"x" * ws_live.MAX_JPEG_BYTES).decode()
    message = dict(image, crop_jpeg=boundary_jpeg)
    results = []
    capture = threading.Thread(target=lambda: results.append(lane.send([message, dict(status, extra="x" * budget)])))
    capture.start()
    opcode, payload = client_frame(peer)
    assert opcode == 1 and json.loads(payload) == message
    opcode, payload = client_frame(peer)
    assert opcode == 1 and len(payload) == ws_live.MAX_MESSAGE_BYTES
    capture.join(timeout=3)
    assert results == [True]
    assert lane.lane_up and lane.generation == 1


@pytest.mark.parametrize("fragmented", [False, True])
def test_inbound_message_limit_rejects_at_header(link, fragmented):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept()
    if fragmented:
        peer.sendall(server_frame(1, b"{", final=False) + server_header(0, ws_live.MAX_MESSAGE_BYTES))
    else:
        peer.sendall(server_header(1, ws_live.MAX_MESSAGE_BYTES + 1))
    assert client_frame(peer) == (8, struct.pack("!H", 1009))
    assert peer.recv(1) == b""
    assert not lane.lane_up
    assert lane.commands() == []


@pytest.mark.parametrize(("frame", "code"), [
    (b"\x81\x80", 1002),  # Masked server frame.
    (b"\x09\x00", 1002),  # Fragmented control frame.
    (b"\x88\x01x", 1002),  # Incomplete close status.
    (b"\x81\x01\xff", 1007),  # Invalid UTF-8.
    (b"\x82\x00", 1003),  # Binary is outside the enrollment lane.
])
def test_invalid_wire_frames_get_explicit_close(link, frame, code):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept(trailing=frame)
    assert client_frame(peer) == (8, struct.pack("!H", code))
    assert peer.recv(1) == b""
    assert not lane.lane_up


def test_queue_count_limit_keeps_accepted_commands(link):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept()
    messages = [command(str(i)) for i in range(ws_live.MAX_PENDING_COMMANDS + 1)]
    peer.sendall(b"".join(map(command_frame, messages)))
    assert client_frame(peer) == (8, struct.pack("!H", 1008))
    assert lane.commands() == messages[:-1]
    agent.accept(trailing=command_frame(messages[-1]))
    assert lane.commands() == messages[-1:]


def test_queue_byte_limit(link):
    agent, start_lane = link
    lane = start_lane()
    peer = agent.accept()
    first = command("first", extra="x" * (ws_live.MAX_MESSAGE_BYTES // 2))
    peer.sendall(command_frame(first) + command_frame(command("overflow", extra=first["extra"])))
    assert client_frame(peer) == (8, struct.pack("!H", 1008))
    assert lane.commands() == [first]


def test_retry_close_and_generation_boundaries(link):
    agent, start_lane = link
    lane = start_lane(listening=False, wait=0.05)
    assert lane.commands() == []
    assert not lane.lane_up and lane.generation == 0
    agent.start()
    first = agent.accept()
    wait_until(lambda: lane.lane_up)
    assert lane.generation == 1
    close = struct.pack("!H", 1001) + b"restart"
    first.sendall(server_frame(1, b'{"type":', final=False) + server_frame(8, close))
    assert client_frame(first) == (8, close)
    assert first.recv(1) == b""
    first.close()

    second = agent.accept(trailing=command_frame(command("clean connection")))
    assert lane.commands() == [command("clean connection")]
    assert lane.lane_up and lane.generation == 2
    second.sendall(server_header(1, 200) + b"partial")
    second.close()  # Unexpected EOF in the middle of a frame.
    third = agent.accept(trailing=command_frame(command("after EOF")))
    assert lane.commands() == [command("after EOF")]
    assert lane.generation == 3
    lane.close()
    assert client_frame(third) == (8, struct.pack("!H", 1000))
    assert third.recv(1) == b""
    assert not lane.lane_up
    assert not lane.send([{"type": "enrollment_status", "session_id": SESSION}])
    assert lane.commands() == []
    agent.listener.settimeout(ws_live.RETRY_DELAY * 2)
    with pytest.raises(socket.timeout):
        agent.listener.accept()


def test_close_wakes_command_waiter(link):
    agent, start_lane = link
    lane = start_lane(wait=30)
    peer = agent.accept()
    wait_until(lambda: lane.lane_up)
    received = []
    poller = threading.Thread(target=lambda: received.append(lane.commands()), daemon=True)
    poller.start()
    lane.close()
    poller.join(timeout=1)
    assert received == [[]]
    assert client_frame(peer) == (8, struct.pack("!H", 1000))


def test_send_batch_stays_on_original_generation(link):
    agent, start_lane = link
    lane = start_lane()
    first = agent.accept()
    wait_until(lambda: lane.lane_up)
    message = {"type": "enrollment_status", "session_id": SESSION}
    new_peers = []

    def batch():
        yield message
        opcode, payload = client_frame(first)
        assert opcode == 1 and json.loads(payload) == message
        first.close()
        new_peers.append(agent.accept())
        wait_until(lambda: lane.generation == 2)
        yield message

    assert not lane.send(batch())
    second = new_peers[0]
    second.sendall(server_frame(9, b"new connection"))
    assert client_frame(second) == (10, b"new connection")
