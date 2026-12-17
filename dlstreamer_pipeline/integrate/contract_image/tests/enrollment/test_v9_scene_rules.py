"""V9 scene_windows (2026-12-17): clips off by default (one picture per window), and one time rule: a window's times
hang off its LAST frame, so a burst after a (re)connect never puts the window end in the future."""
import queue
import threading
import time

import sys
from pathlib import Path

import numpy as np

import scene_windows as sw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "../v8code"))  # her V8 helpers (as test_v9_wire.py)


def _worker(plan):
    w = sw.V9Windows.__new__(sw.V9Windows)
    w.plan, w.frames, w.start_pts, w.last_pts = plan, [], None, None
    w.source_start, w.pressure = 0, True  # pressure: windows close without model work
    w.analysis_slot, w.pending, w.done = threading.Semaphore(1), queue.Queue(maxsize=1), queue.Queue(maxsize=16)
    w.stopped = threading.Event()
    return w


PLAN = sw.V9Plan("scene-1", 1, "s", 4_000_000_000, 4_000_000_000, 1, False, ((None, None),))


def test_burst_window_ends_at_its_last_frame():
    w = _worker(PLAN)
    now = time.time_ns()
    # 4.2 s of video arrive in 0.5 s (reconnect burst): arrival times squeezed, stream times keep their spacing
    for i in range(22):
        w.add_frame((i * 200_000_000, now - 500_000_000 + i * 23_000_000, None))
    window, _, _ = w.done.get_nowait()
    last_pts, last_wall = 3_800_000_000, now - 500_000_000 + 19 * 23_000_000
    assert (window.anchor_pts, window.anchor_utc_ns) == (last_pts, last_wall)
    end = window.utc_seconds(window.end_pts)
    assert end - last_wall / 1e9 <= 0.2 + 1e-6  # within one frame of its last frame (first-frame anchor: +3.5 s)
    assert abs((window.utc_seconds(last_pts) - window.utc_seconds(0)) - 3.8) < 1e-6  # video spacing kept
    # as sent: the window end is never in the future and never before its last frame
    from pipeline.v8_events import V8EventPipeline, utc
    from datetime import datetime
    pipeline = V8EventPipeline.__new__(V8EventPipeline)
    pipeline.config = {"deployment_id": "d", "config_revision": 1}
    pipeline.camera_id = pipeline.frame_base = "cam01"
    pipeline.session_id, pipeline.telemetry = "s", None
    sent = []
    pipeline._persist = lambda observation, evidence=(), embeddings=(): sent.append(observation)
    before = time.time()
    sw._emit_v9_window(pipeline, window, None, None, utc)  # results None = skipped window (no models needed)
    after = time.time()
    ended = datetime.fromisoformat(sent[0]["window"]["ended_at"].replace("Z", "+00:00")).timestamp()
    assert last_wall / 1e9 - 1e-3 <= ended <= after + 1e-3
    assert ended <= max(before, last_wall / 1e9) + 1e-3 or ended <= after


def test_clips_off_by_default_in_v9(monkeypatch):
    monkeypatch.setattr(sw, "ENGINE_V9", True)
    monkeypatch.setattr(sw, "CLIP_ASKED", False)
    monkeypatch.setattr(sw, "CLIP", False)
    assert not sw.clips_on()
    src = "urisourcebin name=usrc uri=rtsp://x ! decodebin3"
    assert sw.clip_source(src) == src and sw._clip_tail() == ""
    assert sw.ring_bytes() == sw.clip_offset()  # no clip area in the ring
    w = _worker(PLAN)
    w._clip = lambda window: (_ for _ in ()).throw(AssertionError("clip requested with clips off"))
    w._analyse = lambda window: []
    t = threading.Thread(target=w._models, daemon=True)
    t.start()
    window = sw.V9Window(PLAN, "w", 0, 4_000_000_000, 0, time.time_ns(), 0, 1, ((0, time.time_ns(), np.zeros((2, 2, 3))),))
    w.analysis_slot.acquire()
    w.pending.put_nowait(window)
    _, clip, _ = w.done.get(timeout=5)
    w.stopped.set()
    t.join(2)
    assert clip is None


def test_clips_back_with_scene_clips_1(monkeypatch):
    monkeypatch.setattr(sw, "ENGINE_V9", True)
    monkeypatch.setattr(sw, "CLIP_ASKED", True)
    assert sw.clips_on()
    assert "parsebin" in sw.clip_source("urisourcebin name=usrc uri=rtsp://x ! decodebin3")
