"""V9 scene_windows (2026-12-17): clips off by default (one picture per window), and one time rule: a window's times
hang off its LAST frame, so a burst after a (re)connect never puts the window end in the future."""
import json
import queue
import threading
import time
import uuid

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import scene_windows as sw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "../v8code"))  # her V8 helpers (as test_v9_wire.py)


def _worker(plan):
    w = sw.V9Windows.__new__(sw.V9Windows)
    w.plan, w.frames, w.start_pts, w.last_pts = plan, [], None, None
    w.source_start, w.pressure = 0, True  # pressure: windows close without model work
    w.analysis_slot, w.pending, w.done = threading.Semaphore(1), queue.Queue(maxsize=1), queue.Queue(maxsize=16)
    w.stopped = threading.Event()
    w.motion_gate, w.picture_check, w.send_settle = False, False, True
    w.last_sent, w.moving = {}, {}
    w.last_active_pts = w.clip_state = None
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


@pytest.mark.parametrize("enabled", [False, True])
def test_v9_worker_uses_engine_clip_capability(monkeypatch, enabled):
    monkeypatch.setattr(sw, "ENGINE_V9", True)
    monkeypatch.setattr(sw, "CLIP_ASKED", enabled)
    monkeypatch.setattr(sw, "CLIP", False)
    src = "urisourcebin name=usrc uri=rtsp://x ! decodebin3"
    assert ("parsebin" in sw.clip_source(src)) == enabled
    assert bool(sw._clip_tail()) == enabled
    assert sw.ring_bytes() == sw.clip_offset() + (sw.CLIP_MAX if enabled else 0)
    paths = sw.worker_paths({"name": "cam", "scene_shm": SimpleNamespace(name="ring")},
                            None, {"cam#scene": None})
    # Spawned workers import the module without the engine-only flag.
    monkeypatch.setattr(sw, "ENGINE_V9", False)
    assert not sw.clips_on()
    ring = SimpleNamespace(h=np.zeros(sw.HDR // 8, dtype=np.int64))
    monkeypatch.setattr(sw, "Ring", lambda name: ring)
    monkeypatch.setitem(sys.modules, "model_server", SimpleNamespace(
        Remote=lambda *args: SimpleNamespace(),
        make_extractors=lambda *args: (None, SimpleNamespace(compiled=SimpleNamespace()), None),
    ))
    worker = sw.V9Windows("cam", dict(paths, model_info={}))
    worker.plan = PLAN
    worker.motion_gate = worker.picture_check = False
    requested = []
    clip = (b"mp4", 0, PLAN.duration_ns - 1, 20, 20)

    def request_clip(ring, start, end):
        requested.append((start, end))
        return clip

    monkeypatch.setattr(sw, "request_clip", request_clip)
    results = [(None, None, [(0, np.ones(768))], None, ())]
    worker._analyse = lambda window: results
    worker.add_frame((0, time.time_ns(), None))
    worker.add_frame((PLAN.duration_ns, time.time_ns(), None))
    worker.models.start()
    try:
        _, result_clip, actual = worker.done.get(timeout=5)
    finally:
        worker.stop()
        worker.models.join(2)
    assert actual is results
    assert requested == ([(0, PLAN.duration_ns)] if enabled else [])
    assert result_clip == (clip if enabled else None)


def test_quiet_frames_do_not_send_on_candidate_spacing(monkeypatch):
    monkeypatch.setattr(sw, "QUIET_S", 300)
    monkeypatch.setattr(sw, "CHANGE", True)
    monkeypatch.setattr(sw, "SETTLE", True)
    plan = replace(PLAN, duration_ns=2_000_000_000, interval_ns=3_000_000_000)
    worker = _worker(plan)
    worker.pressure = False
    worker.picture_check = True
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    wall = time.time_ns()
    for start in (0, 3_000_000_000, 6_000_000_000, 300_000_000_000):
        for offset in (0, 1_900_000_000, 2_000_000_000):
            worker.add_frame((start + offset, wall + start + offset, frame))
        if start not in (0, 300_000_000_000):
            assert worker.pending.empty()
            continue
        window = worker.pending.get_nowait()
        assert (window.start_pts, window.end_pts, len(window.frames)) == (start, start + plan.duration_ns, 2)
        assert window.reasons == {None: "quiet"}
        worker.analysis_slot.release()
    assert worker.done.empty()


def test_motion_must_reach_scope_and_settled_window_is_sent_once(monkeypatch):
    inside, outside = (0, 0, .5, 1), (.5, 0, 1, 1)
    plan = replace(PLAN, scopes=(("left", inside), ("right", outside)))
    worker = _worker(plan)
    worker.pressure = False
    worker.picture_check = worker.motion_gate = True
    worker.last_sent = {"left": 99, "right": 99}  # a recent quiet check
    empty = np.zeros((32, 64, 3), dtype=np.uint8)
    moving = empty.copy()
    moving[:, :32] = 255

    def close(second, gate, last):
        worker.active_real = second if gate else 0
        worker.start_pts = second * 10**9
        worker.frames = [(worker.start_pts + i * 200_000_000, (second * 10**9) + i * 200_000_000,
                          empty if i < 5 else last) for i in range(20)]
        worker._close(worker.start_pts + PLAN.duration_ns)
        if worker.pending.empty():
            return None
        window = worker.pending.get_nowait()
        worker.analysis_slot.release()
        return window

    assert close(100, False, moving) is None
    changing = close(104, True, moving)
    assert changing.reasons == {"left": "change"}
    assert changing.selected_scopes() == (("left", inside),)
    assert changing.starts
    assert close(108, False, empty).reasons == {"left": "settle"}
    assert close(112, False, empty) is None


def test_clips_follow_activity_scene_action_and_long_gap():
    worker = _worker(PLAN)
    worker.clip_state = None
    window = sw.V9Window(PLAN, "id", 0, PLAN.duration_ns, 0, 0, 1, 1, (), {None: "change"}, True)
    vec = np.array([1., 0.])
    action = np.zeros(174)
    action[0] = .8
    results = [(None, None, [(0, vec)], action, (0,))]
    assert worker._clip_due(window, results)
    worker._commit_clip(window, results)
    ongoing = replace(window, starts=False, start_pts=PLAN.duration_ns)
    assert not worker._clip_due(ongoing, results)
    assert not worker._clip_due(replace(ongoing, reasons={None: "settle"}), results)
    assert not worker._clip_due(replace(ongoing, reasons={None: "quiet"}), results)
    assert worker._clip_due(ongoing, [(None, None, [(0, vec[::-1])], action, (0,))])
    assert worker._clip_due(ongoing, [(None, None, [(0, vec)], np.roll(action, 1), (0,))])
    assert worker._clip_due(replace(ongoing, start_pts=600 * 10**9), results)


@pytest.mark.parametrize("case", ["clip", "future_tail", "short_clip", "rejected", "zone_shared_clip", "rounded_tail"])
def test_scene_wire_media_timestamps_and_persist_fallback(monkeypatch, case):
    schemas = Path(__file__).resolve().parents[2] / "runtime/image_schema_v9_hos"
    monkeypatch.syspath_prepend(str(schemas))
    from contract_tools import utc as parse_utc, validate_window
    from pipeline.v8_events import V8EventPipeline, utc

    example = json.loads((schemas / "scene-window.example.json").read_text())
    binding, reference = example["binding"], example["analysed"]["observation"]
    pipeline = V8EventPipeline.__new__(V8EventPipeline)
    pipeline.config = {"deployment_id": reference["deployment_id"], "config_revision": reference["config_revision"]}
    pipeline.camera_id = pipeline.frame_base = reference["camera_id"]
    pipeline.session_id, pipeline.telemetry = reference["stream_session_id"], None
    packages = []

    def persist(event, evidence=(), embeddings=()):
        packages.append(dict(observation=event, evidence=[meta for meta, _ in evidence], embeddings=list(embeddings)))
        return case != "rejected" or len(packages) > 1

    pipeline.store = SimpleNamespace(persist=persist)
    now = 1_796_200_000
    monkeypatch.setattr(sw.time, "time", lambda: now)
    plan = sw.V9Plan(binding["use_case_id"], reference["config_revision"], pipeline.session_id,
                     2_000_000_000, 2_000_000_000, 1, True, ((None, None),))
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    anchor_pts = 2_800_000_000
    anchor_ns = now * 10**9 - (50_000_000 if case == "future_tail" else 500_000_000)
    middle_pts = 2_000_000_000
    frames = ((1_000_000_000, anchor_ns - 40_000_000, frame),
              (middle_pts, anchor_ns - 20_000_000, frame), (anchor_pts, anchor_ns, frame))
    window = sw.V9Window(plan, str(uuid.uuid4()), 1_000_000_000, 3_000_000_000,
                         anchor_pts, anchor_ns, 1, len(frames), frames)
    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 1
    scores = np.full(174, 1 / 174)
    clip_end = {"short_clip": 2_900_000_000, "rounded_tail": 2_999_999_999}.get(case, 3_100_000_000)
    action_pts = [frames[0][0]] * 8 + [anchor_pts] * 8
    results = [(None, None, [(middle_pts, vector)], scores, action_pts)]
    if case == "zone_shared_clip":
        binding = dict(binding, scope="geometry", geometry_ids=["left", "right"])
        scopes = (("left", (0, 0, .5, 1)), ("right", (.5, 0, 1, 1)))
        window = replace(window, plan=replace(plan, scopes=scopes), reasons={"left": "change", "right": "change"})
        results = [(zone, box, [(middle_pts, vector)], scores, action_pts) for zone, box in scopes]
    sw._emit_v9_window(pipeline, window, (b"mp4", 400_000_000, clip_end, 1920, 1080),
                       results, utc)

    assert len(packages) == (2 if case in ("rejected", "zone_shared_clip") else 1)
    for package in packages:
        validate_window(package, binding)
    first = packages[0]
    event = first["observation"]
    media, = first["evidence"]
    assert event["observed_at"] == utc(min(now, window.utc_seconds(window.end_pts)))
    assert event["action"]["frames_ended_at"] == utc(anchor_ns / 1e9)
    assert first["embeddings"][0]["captured_at"] == utc(window.utc_seconds(middle_pts))
    if case in ("future_tail", "short_clip"):
        assert media["evidence_type"] == "frame"
        assert media["captured_at"] == first["embeddings"][0]["captured_at"]
        assert "clip_observation_id" not in event["window"]
    else:
        assert media["evidence_type"] == "clip"
        assert media["captured_at"] == media["clip_started_at"] == utc(window.utc_seconds(400_000_000))
        assert event["observed_at"] <= media["clip_ended_at"] == utc(window.utc_seconds(clip_end)) <= utc(now)
        offset = parse_utc(first["embeddings"][0]["captured_at"]) - parse_utc(media["clip_started_at"])
        assert offset.total_seconds() == 1.6
    if case == "rejected":
        skipped = packages[1]["observation"]
        assert skipped["observation_id"] == event["observation_id"]
        assert skipped["window"]["window_id"] == event["window"]["window_id"]
        assert skipped["window"]["status"] == "skipped_pressure"
        assert "clip_observation_id" not in skipped["window"]
        assert "action" not in skipped
    if case == "zone_shared_clip":
        second = packages[1]
        assert event["zone_id"] == "left" and media["width"] == 1920
        assert second["observation"]["zone_id"] == "right"
        assert second["observation"]["window"]["clip_observation_id"] == event["observation_id"]
        assert second["evidence"][0]["evidence_type"] == "scene_region_crop"
