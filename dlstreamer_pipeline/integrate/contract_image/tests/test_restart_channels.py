"""Restarted event process gets fresh model-server reply channels (C8 root cause, 2026-12-22).

Bug: a camera's event process killed while waiting for a model-server reply (model_server.Remote -> Queue.get(timeout))
keeps that queue's cross-process read lock forever; the restarted process reused the queue and never got a reply again.
Fix: contract_glue.renew_reply_channels() gives the camera new reply pipes on every restart (registered with the model
server by "__add__"), and model_server.Remote numbers requests per process, so a late reply for the killed process is
ignored. Device-free: a stand-in model server echoes requests; the real Remote / ConnReply classes are used.
Run: python3 tests/test_restart_channels.py   (also collected by pytest)
"""
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
from pathlib import Path

import shutil
import tempfile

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

CAM = "cam01"


def fake_server(requests, responses, stale):
    """Model server stand-in: "__add__" replaces a reply channel (as model_server.serve); a request is answered with
    ("ok", rid). stale = [(cam, rid)] answered first with ("STALE", rid): a late reply meant for the killed process."""
    while True:
        message = requests.get()
        if message is None:
            return
        if message[0] == "__add__":
            responses[message[1]] = message[2]
            for cam, rid in stale:
                responses[cam].put((rid, "STALE"))
            stale.clear()
            continue
        cam, rid, kind, tensor = message
        responses[cam].put((rid, "ok"))


def waiting_process(requests, response):
    """Old event process: sends one request and waits for the reply that never comes (server holds it)."""
    remote = model_server.Remote("body", "unanswered", requests, response)
    remote([b"x"])


def new_process(requests, response, out):
    """Restarted event process: three model calls through the real Remote."""
    remote = model_server.Remote("body", CAM, requests, response)
    got = []
    t = time.monotonic()
    try:
        for _ in range(3):
            got.append(remote([b"x"])["out"])
        out.put(("ok", got, round(time.monotonic() - t, 2)))
    except Exception as exc:  # noqa: BLE001
        out.put((type(exc).__name__, got, round(time.monotonic() - t, 2)))


def run(renew):
    ctx = mp.get_context("spawn")
    requests = ctx.Queue()
    responses = {CAM: ctx.Queue()}                 # as integrate9 at start-up: one mp.Queue per camera
    paths = {"model_server": (requests, responses[CAM])}
    old = ctx.Process(target=waiting_process, args=(requests, responses[CAM]))
    old.start()
    time.sleep(1.5)                                # old process is now inside Queue.get(timeout=60), holding the lock
    os.kill(old.pid, signal.SIGKILL)
    old.join()
    first = requests.get(timeout=5)                # the killed process's request, still unanswered
    assert first[0] == "unanswered"
    # a late reply for the killed process, with the request number a new process uses first under the old numbering
    stale = [(CAM, 1)]
    server = threading.Thread(target=fake_server, args=(requests, responses, stale), daemon=True)
    server.start()
    if renew:
        paths = contract_glue.renew_reply_channels(ctx, CAM, requests, responses, paths)
    out = ctx.Queue()
    new = ctx.Process(target=new_process, args=(paths["model_server"][0], paths["model_server"][1], out))
    new.start()
    try:
        result = out.get(timeout=75)
    finally:
        new.kill()
        new.join()
        requests.put(None)
    return result


def test_restart_gets_fresh_reply_channel_and_ignores_late_reply():
    status, got, seconds = run(renew=True)
    assert status == "ok", (status, got, seconds)
    assert got == ["ok", "ok", "ok"], got        # never the late reply meant for the killed process
    assert seconds < 10, seconds


def test_without_renewal_the_old_queue_is_stuck():
    """Control: proves this test reproduces the bug (the reused queue's lock is held by the killed process)."""
    status, got, seconds = run(renew=False)
    assert status == "Empty" and got == [], (status, got, seconds)


if __name__ == "__main__":
    test_restart_gets_fresh_reply_channel_and_ignores_late_reply()
    print("PASS restart: fresh reply channel, 3 replies, late reply ignored")
    test_without_renewal_the_old_queue_is_stuck()
    print("PASS control: without renewal the reused queue stays stuck (bug reproduced)")
    print("ALL PASS")
