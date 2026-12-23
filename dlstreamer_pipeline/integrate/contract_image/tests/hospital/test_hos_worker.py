"""Per-camera background worker for pose/staff requests on the camera's own "#hos" line (V9-hos design 8.2)."""
import threading
import time

import numpy as np

import hos_models as hm

from hos_worker import HosJob, HosWorker


def synthetic_pose_output():
    out = np.zeros((1, 56, 5376), np.float32)
    out[0, 0:5, 3] = (256, 256, 100, 400, 0.9)
    pts = {5: (230, 120), 6: (282, 120), 11: (236, 260), 12: (276, 260)}  # upright torso
    for k, (x, y) in pts.items():
        out[0, 5 + 3 * k:8 + 3 * k, 3] = (x, y, 0.9)
    return out


def worker(remote=None, crop=None, maxsize=8):
    remote = remote or (lambda kind: (lambda tensor: hm.pose_rows(synthetic_pose_output()) if kind == "fall_pose"
                                       else np.array([[0.0, 2.0]])))  # the server replies with the kept pose rows
    crop = crop or (lambda pts, x1, y1, x2, y2: np.zeros((y2 - y1, x2 - x1, 3), np.uint8))
    w = HosWorker("cam", remote, crop, maxsize=maxsize)
    w.start()
    return w


def job(kind="fall_pose", gen=0, box=(100, 100, 200, 500)):
    return HosJob(kind=kind, subject="p1", pts=123, t=10.0, box=box, generation=gen, frame_size=(1920, 1080))


def wait_for(fn, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = fn()
        if got:
            return got
        time.sleep(0.005)
    return fn()


def test_worker_never_blocks_submit():
    started, release = threading.Event(), threading.Event()

    def slow(kind):
        def call(tensor):
            started.set()
            release.wait(5)
            return None
        return call
    w = worker(remote=slow)
    w.submit(job())
    assert started.wait(2)
    t0 = time.monotonic()
    for _ in range(19):
        w.submit(job())
    assert time.monotonic() - t0 < 0.05
    assert w.counters["dropped"] == 19 - 8
    release.set()
    w.stop()


def test_worker_drops_stale_generation():
    release = threading.Event()

    def slow(kind):
        def call(tensor):
            release.wait(5)
            return synthetic_pose_output()
        return call
    w = worker(remote=slow)
    w.submit(job(gen=1))
    w.set_generation(2)
    release.set()
    assert wait_for(lambda: w.counters["stale"] == 1)
    assert w.results() == []
    w.stop()


def test_worker_skip_reply_counted():
    w = worker(remote=lambda kind: (lambda tensor: None))
    w.submit(job())
    assert wait_for(lambda: w.counters["pose_skipped"] == 1)
    assert w.results() == [] and w.counters["pose_req"] == 1
    w.stop()


def test_worker_crop_gone_counted():
    w = worker(crop=lambda *a: None)
    w.submit(job())
    assert wait_for(lambda: w.counters["crop_gone"] == 1)
    assert w.results() == [] and w.counters["pose_req"] == 0
    w.stop()


def test_worker_pose_result_in_frame_coords():
    w = worker()
    w.submit(job())
    res = wait_for(w.results)
    assert len(res) == 1
    r = res[0]
    assert r.kind == "fall_pose" and r.subject == "p1" and r.t == 10.0 and r.generation == 0
    assert r.pose is not None and r.pose.fallen is False and r.pose.torso_deg > 45 and r.pose.t == 10.0
    x1, y1, x2, y2 = r.frame_box
    assert 90 - 1 <= x1 and x2 <= 210 + 1 and 60 - 1 <= y1 and y2 <= 540 + 1
    w.stop()


def test_worker_staff_result():
    w = worker()
    w.submit(job(kind="staff"))
    res = wait_for(w.results)
    assert len(res) == 1 and res[0].staff_prob > 0.85 and w.counters["staff_req"] == 1
    w.stop()


def test_drain_leftovers_survives_a_torn_reply():
    """Contract run 2026-12-23 (C6): an event process stopped half-way through reading a 1.2 MB pose reply left the
    rest of the message in its old reply pipe; the engine's leftover drain then raised UnpicklingError and the camera
    could not be added live. A torn leftover must only end the drain (the line is replaced right after)."""
    import multiprocessing as mp
    import queue
    import contract_glue
    reader, writer = mp.Pipe(duplex=False)
    writer.send_bytes(b"\x00" * 64)  # the tail of a message whose start was read by the stopped process
    q = contract_glue.ConnReply(reader)
    assert contract_glue.drain_leftovers(q) == 0
    plain = queue.Queue()
    for item in (1, 2, 3):
        plain.put(item)
    assert contract_glue.drain_leftovers(plain) == 3 and plain.empty()


def test_stop_waits_for_the_request_in_progress():
    """Contract run 2026-12-23: the event process closed the camera's frame memory while a staff crop was still being
    cut ("operation forbidden on released memoryview"). stop() returns only after the job in progress ends."""
    import threading
    import time
    started, finished = threading.Event(), threading.Event()

    def slow_crop(pts, x1, y1, x2, y2):
        started.set()
        time.sleep(0.3)
        finished.set()
        return np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    w = worker(crop=slow_crop)
    w.submit(job("staff"))
    assert started.wait(2)
    w.stop()
    assert finished.is_set() and not w.is_alive()


def test_drain_never_blocks_on_a_private_reply_line():
    """Final review I3: a torn leftover whose bytes look like the start of a long message made recv() wait for bytes
    that never come, on the engine's main loop. Private lines are replaced by renew_reply_channels: never read them."""
    import multiprocessing as mp
    import os
    import struct
    import threading
    import contract_glue
    reader, writer = mp.Pipe(duplex=False)
    os.write(writer.fileno(), struct.pack("!i", 100000) + b"\x80" * 16)  # a length header, then only 16 bytes
    done = []
    t = threading.Thread(target=lambda: done.append(contract_glue.drain_leftovers(contract_glue.ConnReply(reader))),
                         daemon=True)
    t.start()
    t.join(2.0)
    assert done == [0]
    writer.close()


def test_no_request_after_live_disable_during_crop():
    """Final review I6: a crop in progress when fall/staff is turned off must not send its request afterwards."""
    calls, w_box = [], []

    def crop(pts, x1, y1, x2, y2):
        w_box[0].set_generation(1)  # the rules thread turns the use case off while this crop is being cut
        return np.zeros((y2 - y1, x2 - x1, 3), np.uint8)

    def remote(kind):
        return lambda tensor: calls.append(kind) or np.array([[0.0, 2.0]])
    w = HosWorker("cam", remote, crop)
    w_box.append(w)
    w.start()
    w.submit(job(kind="staff", gen=0))
    assert wait_for(lambda: w.counters["stale"] >= 1)
    w.stop()
    assert calls == []


def test_stop_waits_for_a_crop_in_progress():
    """Final review I7: stop() returns only after any crop reading frame memory is over (the caller unmaps it next),
    even past its timeout; no crop starts after stop()."""
    inside, finished = threading.Event(), []

    def crop(pts, x1, y1, x2, y2):
        inside.set()
        time.sleep(0.4)
        finished.append(True)
        return np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    w = worker(crop=crop)
    w.submit(job())
    assert inside.wait(2)
    w.stop(timeout=0.05)
    assert finished == [True]
    n = len(finished)
    w.submit(job())
    time.sleep(0.2)
    assert len(finished) == n
