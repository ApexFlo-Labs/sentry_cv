"""Private model-server lines per event process (C8 fix, 2026-12-22).

Bugs (both reproduced live on the image):
1. a camera's event process killed while waiting for a reply kept the reply queue's read lock; its restarted process
   reused the queue and never got a reply again (that camera "healthy", no events).
2. all cameras wrote requests into ONE shared queue; a process killed half-way through writing a large request left
   half a message there and the model server waited for the rest forever (EVERY camera without events).
Fix: contract_glue.renew_reply_channels gives each event process its own request and reply pipes; the model server
reads each request line in its own thread (contract_glue.serve_lines); model_server.Remote request ids carry the
process id so a late reply for a killed process is ignored. Device-free: the real serve_lines / Remote / ConnReply with
a stand-in model (echo). Controls show each bug with the old wiring.
Run: python3 tests/test_restart_channels.py   (also collected by pytest)
"""
import multiprocessing as mp
import os
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTEGRATE = HERE.parents[1]                      # dlstreamer_pipeline/integrate (model_server.py, her code)
sys.path[:0] = [str(HERE.parent), str(INTEGRATE)]
os.environ.setdefault("SCENE_WINDOWS", "0")
os.environ.setdefault("TEST_UNPATCHED_REMOTE", "0")

import restart_channels_patch  # noqa: E402
from patchlib import patch     # noqa: E402

# model_server.py is her file: test the copy the build makes (restart_channels_patch applied), as the image runs it
_COPY = Path(tempfile.mkdtemp(prefix="restart_channels_"))
shutil.copy(INTEGRATE / "model_server.py", _COPY / "model_server.py")
if os.environ["TEST_UNPATCHED_REMOTE"] != "1":
    patch(_COPY / "model_server.py", restart_channels_patch.REMOTE)
sys.path.insert(0, str(_COPY))

import contract_glue  # noqa: E402
import model_server   # noqa: E402

assert Path(model_server.__file__).parent == _COPY


def start_server(requests, responses):
    """The model server's request side (contract_glue.serve_lines, as the patched serve) with an echo model."""
    def handle(message):
        cam, rid, kind, tensor = message
        responses[cam].put((rid, "STALE" if kind == "stale" else "ok"))
    thread = threading.Thread(target=contract_glue.serve_lines, args=(requests, responses, handle, threading.Lock()),
                              daemon=True)
    thread.start()
    return thread


def waiting_process(requests, response):
    """An event process waiting for a reply that never comes."""
    model_server.Remote("body", "nobody", requests, response)([b"x"])


def torn_writer(requests, response, cam, started):
    """An event process killed half-way through sending a request: the message header (as multiprocessing writes it:
    4-byte big-endian length) promises 1 MB, only part of the body is written, then the process is killed."""
    fd = requests.conn.fileno() if isinstance(requests, contract_glue.ConnReply) else requests._writer.fileno()
    os.write(fd, struct.pack("!i", 1 << 20) + b"\0" * 4096)
    started.set()
    time.sleep(600)


def calls(requests, response, cam, out, n=3):
    """An event process making n model calls through the real Remote."""
    remote = model_server.Remote("body", cam, requests, response)
    got, t = [], time.monotonic()
    try:
        for _ in range(n):
            got.append(remote([b"x"])["out"])
        out.put(("ok", got, round(time.monotonic() - t, 2)))
    except Exception as exc:  # noqa: BLE001
        out.put((type(exc).__name__, got, round(time.monotonic() - t, 2)))


def result_of(ctx, target, args, timeout=75):
    out = ctx.Queue()
    p = ctx.Process(target=target, args=(*args, out))
    p.start()
    try:
        return out.get(timeout=timeout)
    finally:
        p.kill()
        p.join()


def lines(ctx, cam, requests, responses, renew):
    paths = {"model_server": (requests, responses[cam])}
    if renew:
        paths = contract_glue.renew_reply_channels(ctx, cam, requests, responses, paths)
    return paths


def reply_lock_case(renew):
    """Bug 1: kill a process while it waits for a reply, start its replacement on the same camera."""
    ctx = mp.get_context("spawn")
    requests, responses = ctx.Queue(), {"cam01": ctx.Queue(), "nobody": ctx.Queue()}
    if renew:
        start_server(requests, responses)
    paths = lines(ctx, "cam01", requests, responses, renew)
    old = ctx.Process(target=waiting_process, args=(requests, paths["model_server"][1]))
    old.start()
    time.sleep(1.5)                                  # inside Remote -> get(timeout=60)
    os.kill(old.pid, signal.SIGKILL)
    old.join()
    if not renew:                                    # old wiring: the request sits in the shared queue
        assert requests.get(timeout=5)[0] == "nobody"
        start_server(requests, responses)
    paths = lines(ctx, "cam01", requests, responses, renew)
    requests.put(("cam01", 1, "stale", b""))         # a late reply for the killed process (old numbering: id 1)
    time.sleep(0.5)
    try:
        return result_of(ctx, calls, (*paths["model_server"], "cam01"))
    finally:
        requests.put(None)


def torn_request_case(renew):
    """Bug 2: kill cam01's process half-way through writing a large request; does cam02 still get replies?"""
    ctx = mp.get_context("spawn")
    requests, responses = ctx.Queue(), {"cam01": ctx.Queue(), "cam02": ctx.Queue()}
    start_server(requests, responses)
    p1 = lines(ctx, "cam01", requests, responses, renew)
    started = ctx.Event()
    writer = ctx.Process(target=torn_writer, args=(*p1["model_server"], "cam01", started))
    writer.start()
    assert started.wait(30)                          # half a request is now in its line
    time.sleep(0.5)
    os.kill(writer.pid, signal.SIGKILL)
    writer.join()
    p1 = lines(ctx, "cam01", requests, responses, renew)  # its restart (renewal closes the dead process's line)
    p2 = lines(ctx, "cam02", requests, responses, renew)
    try:
        other = result_of(ctx, calls, (*p2["model_server"], "cam02"), timeout=20)
        restarted = result_of(ctx, calls, (*p1["model_server"], "cam01"), timeout=20)
        return other, restarted
    except Exception as exc:  # noqa: BLE001 - no answer at all: the server is stuck
        return (type(exc).__name__, [], None), None
    finally:
        try:
            requests.put(None)
        except Exception:  # noqa: BLE001
            pass


def test_restarted_process_gets_replies_and_ignores_late_reply():
    status, got, seconds = reply_lock_case(renew=True)
    assert (status, got) == ("ok", ["ok", "ok", "ok"]), (status, got, seconds)
    assert seconds < 10, seconds


def test_process_killed_mid_request_breaks_only_its_own_line():
    other, restarted = torn_request_case(renew=True)
    assert other[:2] == ("ok", ["ok", "ok", "ok"]), other          # the other camera is not affected
    assert restarted[:2] == ("ok", ["ok", "ok", "ok"]), restarted  # the killed camera's new process works


def test_control_old_wiring_reply_lock():
    """Old wiring: the restarted process never gets a reply (bug 1 reproduced)."""
    status, got, seconds = reply_lock_case(renew=False)
    assert status == "Empty" and got == [], (status, got, seconds)


def test_control_old_wiring_shared_request_queue():
    """Old wiring: after a torn request in the shared queue no camera gets replies (bug 2 reproduced)."""
    other, _ = torn_request_case(renew=False)
    assert other[0] != "ok", other


def failing_server(requests):
    def handle(message):
        raise RuntimeError("device lost")
    contract_glue.serve_lines(requests, {}, handle, threading.Lock())


def test_request_error_still_ends_the_server():
    """As before: an error while handling a request ends the model-server process (exit 1), so the engine's watchdog
    restarts it; also for a request that came on a private line."""
    ctx = mp.get_context("spawn")
    requests = ctx.Queue()
    server = ctx.Process(target=failing_server, args=(requests,))
    server.start()
    reader, writer = ctx.Pipe(duplex=False)
    request_reader, request_writer = ctx.Pipe(duplex=False)
    requests.put(("__add__", "cam01", contract_glue.ConnReply(writer), request_reader))
    request_writer.send(("cam01", 1, "body", b"x"))
    server.join(30)
    alive = server.is_alive()
    server.kill()
    assert not alive and server.exitcode == 1, (alive, server.exitcode)


if __name__ == "__main__":
    test_restarted_process_gets_replies_and_ignores_late_reply()
    print("PASS 1: restarted process gets its replies; a late reply for the killed process is ignored")
    test_process_killed_mid_request_breaks_only_its_own_line()
    print("PASS 2: process killed mid-request: other camera and the restarted camera keep getting replies")
    test_control_old_wiring_reply_lock()
    print("PASS control 1: old wiring - restarted process stuck (bug 1 reproduced)")
    test_control_old_wiring_shared_request_queue()
    print("PASS control 2: old wiring - torn request in the shared queue stops every camera (bug 2 reproduced)")
    test_request_error_still_ends_the_server()
    print("PASS 3: a request error still ends the model server (exit 1) for the watchdog")
    print("ALL PASS")


class _Puts:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def test_renew_includes_hos_line():
    """V9-hos: the camera's "#hos" line (pose/staff worker) is renewed with the others on every event-process start."""
    ctx = mp.get_context("spawn")
    requests = _Puts()
    responses = {"cam": None, "cam#scene": None, "cam#hos": None}
    paths = contract_glue.renew_reply_channels(ctx, "cam", requests, responses,
                                               {"model_server": None, "scene_server": None, "hos_server": None})
    assert [m[1] for m in requests.items] == ["cam", "cam#scene", "cam#hos"]
    assert all(m[0] == "__add__" and len(m) == 4 for m in requests.items)
    assert paths["hos_server"][1] is responses["cam#hos"]
