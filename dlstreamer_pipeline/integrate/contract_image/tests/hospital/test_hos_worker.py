"""Per-camera background worker for pose/staff requests on the camera's own "#hos" line (V9-hos design 8.2)."""
import threading
import time

import numpy as np

from hos_worker import HosJob, HosWorker


def synthetic_pose_output():
    out = np.zeros((1, 56, 5376), np.float32)
    out[0, 0:5, 3] = (256, 256, 100, 400, 0.9)
    pts = {5: (230, 120), 6: (282, 120), 11: (236, 260), 12: (276, 260)}  # upright torso
    for k, (x, y) in pts.items():
        out[0, 5 + 3 * k:8 + 3 * k, 3] = (x, y, 0.9)
    return out


def worker(remote=None, crop=None, maxsize=8):
    remote = remote or (lambda kind: (lambda tensor: synthetic_pose_output() if kind == "fall_pose" else np.array([[0.0, 2.0]])))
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
