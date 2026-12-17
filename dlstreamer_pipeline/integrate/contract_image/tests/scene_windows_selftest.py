"""Self-test of scene_windows.py without the engine: a fake small-frame ring written as cscene.c writes it, the
window thread on top (no models), then the VideoMAE crop/normalize helpers.
    SCENE_WINDOWS=1 SCENE_SIGLIP_N=0 SCENE_ACTION=0 SCENE_QUIET_S=0 SCENE_CHANGE=0 \
        python3 scene_windows_selftest.py <dir holding scene_windows.py> [<integrate dir> <contract schema dir>]
(SCENE_QUIET_S=0 SCENE_CHANGE=0: every window, so the ring/window mechanics are tested; the gate and picture-change
rules are tested in test_scene_trigger.py.)"""
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import scene_windows as sw  # noqa: E402
from multiprocessing import shared_memory  # noqa: E402

assert sw.ENABLED, "run with SCENE_WINDOWS=1"
shm = shared_memory.SharedMemory(create=True, size=sw.ring_bytes())
h = np.ndarray((sw.HDR // 8,), dtype=np.int64, buffer=shm.buf)
h[:] = 0
W, H = 398, 224


def write(n, pts_ns, value):
    off = sw.HDR + (n % sw.SLOTS) * (64 + sw.SLOT_BYTES)
    sh = np.ndarray((5,), dtype=np.int64, buffer=shm.buf, offset=off)
    sh[0] = 0
    np.ndarray((H, W, 4), dtype=np.uint8, buffer=shm.buf, offset=off + 64)[:] = value
    sh[1], sh[2], sh[3], sh[4] = pts_ns, time.time_ns(), W, H
    sh[0] = n
    h[0] = n


w = sw.Windows("selftest", {"scene_shm": shm.name}, dict(sw.settings([]), clip=False))  # no engine here to cut clips
w.start()
fps, seconds = sw.FPS, 13  # 13 s of stream at SCENE_FPS -> 3 closed 4 s windows
for n in range(1, fps * seconds + 1):
    write(n, int((n - 1) * 1e9 / fps), n % 256)
    time.sleep(0.01)
time.sleep(0.5)
s = w.stats
print("stats", s, "ring missed", w.ring.missed)
assert s["windows"] == 3, s
assert s["analysed"] + s["skipped_busy"] == 3, s
assert abs(s["frames"] / s["windows"] - sw.WINDOW_S * fps) <= 1, s
# rebuilt source: timestamps restart -> windows restart, nothing crashes
for n in range(fps * seconds + 1, fps * seconds + 1 + fps * 5):
    write(n, int((n - fps * seconds - 1) * 1e9 / fps), 7)
    time.sleep(0.01)
time.sleep(0.5)
assert w.stats["windows"] == 4, w.stats
# VideoMAE helpers
frames = [(i, 0, np.full((H, W, 3), i, dtype=np.uint8)) for i in range(20)]
crops, pts = sw.action_crops(frames)
assert crops.shape == (16, 224, 224, 3) and crops.dtype == np.uint8 and len(pts) == 16 and pts[0] == 0 and pts[-1] == 19
x = sw.action_input(crops)
assert x.shape == (1, 16, 3, 224, 224) and x.dtype == np.float32
assert sw.pick(20, 4) == [0, 6, 13, 19] and sw.pick(20, 1) == [10]
shm.close()
shm.unlink()

# package output (S5) with her real V8 helpers, checked against the contract schemas (optional 2nd/3rd args:
# the integrate folder holding v8code/, and the contract folder holding the schemas)
if len(sys.argv) > 3:
    import json
    import uuid
    from pathlib import Path
    sys.path.insert(0, f"{sys.argv[2]}/v8code")
    from pipeline.v8_events import V8EventPipeline, utc
    from jsonschema import Draft202012Validator, FormatChecker
    S = Path(sys.argv[3])
    schema = {n: Draft202012Validator(json.loads((S / f"{n}.schema.json").read_text()), format_checker=FormatChecker())
              for n in ("observation", "evidence", "embedding")}
    sent = []

    class Store:
        def persist(self, event, evidence, embeddings):
            sent.append((event, evidence, embeddings))
            return True

    v8 = V8EventPipeline.__new__(V8EventPipeline)
    v8.config = {"deployment_id": "selftest", "config_revision": 1}
    v8.camera_id, v8.session_id, v8.telemetry, v8.store = "cam01", str(uuid.uuid4()), None, Store()
    v8.frame_base = v8.camera_id  # set by V8EventPipeline.__init__ (review_fixes_patch.py F26)
    v8.bindings = [{"app": "scene_search", "scope": "full_frame", "use_case_id": "scene-1"}]
    now = time.time_ns()
    frames = [(i * 200_000_000, now + i * 200_000_000, np.full((H, W, 3), i * 10, dtype=np.uint8)) for i in range(20)]
    win = sw.SceneWindow("cam01", frames, 0, 4_000_000_000)
    rng = np.random.default_rng(0)
    for i in sw.pick(20, 4):
        v = rng.normal(size=768).astype(np.float32)
        win.siglip.append((frames[i][0], v / np.linalg.norm(v)))
    _, win.action_pts = sw.action_crops(frames)
    p = rng.random(174).astype(np.float64)
    win.action = p / p.sum()
    win.clip = (b"\x00\x00\x00\x18ftypisom-fake-mp4", -300_000_000, 4_000_000_000, 1920, 1080)  # keyframe 0.3 s before
    skip = sw.SceneWindow("cam01", frames[10:11], 4_000_000_000, 8_000_000_000)
    skip.status = "skipped_pressure"
    noclip = sw.SceneWindow("cam01", frames, 0, 4_000_000_000)
    noclip.siglip = list(win.siglip)
    assert sw._emit_window(v8, win, utc) == 1 and sw._emit_window(v8, skip, utc) == 1 and sw._emit_window(v8, noclip, utc) == 1
    (ev, media, embs), (ev2, media2, embs2), (ev3, media3, embs3) = sent
    assert [m[0]["evidence_type"] for m in media3] == ["frame"] and all(e["evidence_id"] == media3[0][0]["evidence_id"] for e in embs3)
    assert not list(schema["evidence"].iter_errors(media3[0][0]))  # fallback frame (clip could not be made)
    for name, item in [("observation", ev), ("observation", ev2)] + [("evidence", m[0]) for m in media] + \
                      [("embedding", e) for e in embs]:
        errors = sorted(schema[name].iter_errors(item), key=str)
        assert not errors, f"{name}: {errors[0].message}"
    assert ev["trigger"] == "window" and ev["window"]["status"] == "analysed" and ev["window"]["frame_count"] == 20
    assert len(embs) == 4 and all(e["kind"] == "semantic" for e in embs)
    clip = [m[0] for m in media if m[0]["evidence_type"] == "clip"]
    assert len(clip) == 1 and clip[0]["content_type"] == "video/mp4" and len(ev["evidence_ids"]) == 1  # only the clip
    assert clip[0]["clip_started_at"] <= ev["window"]["started_at"] and clip[0]["clip_ended_at"] >= ev["window"]["ended_at"]
    assert all(e["evidence_id"] == clip[0]["evidence_id"] for e in embs)  # vectors point into the clip
    assert len(ev["action"]["scores"]) == 174 and abs(sum(ev["action"]["scores"]) - 1) < 1e-4
    assert ev2["window"]["status"] == "skipped_pressure" and not media2 and not embs2 and ev2["evidence_ids"] == []
    assert "action" not in ev2
    for e in embs:  # the delivery agent's rule: embeddings are L2-normalized
        assert abs(sum(v * v for v in e["vector"]) - 1) < 0.02
    t0, t1 = ev["window"]["started_at"], ev["window"]["ended_at"]
    assert all(t0 <= e["captured_at"] <= t1 for e in embs), "every vector from a frame inside the window"
    for child in [m[0] for m in media] + embs:  # the delivery agent's association rule
        for f in ("deployment_id", "camera_id", "stream_session_id", "source_frame_id", "presence_id", "use_case_id"):
            assert f not in child or f not in ev or child[f] == ev[f], f"{f} association mismatch"
    print("package check PASS: window with its clip only (4 SigLIP2 into the clip, 174 action scores), window without clip (fallback frame), skipped window: all match the contract")
    # 2026-12-07: only the scopes whose picture changed are sent; windows without a clip send a picture
    sent.clear()
    v8.bindings = [{"app": "scene_search", "scope": "full_frame", "use_case_id": "scene-1"},
                   {"app": "scene_search", "scope": "geometry", "geometry_ids": ["z1"], "use_case_id": "scene-z"}]
    zres = {"box": (0.2, 0.2, 0.6, 0.8), "siglip": list(win.siglip), "action": win.action, "action_pts": win.action_pts}
    zonly = sw.SceneWindow("cam01", frames, 0, 4_000_000_000)
    zonly.todo, zonly.zones = {"z1": "change"}, {"z1": dict(zres)}
    assert sw._emit_window(v8, zonly, utc) == 1, "only the changed zone is sent"
    ev, media, embs = sent[-1]
    assert ev["zone_id"] == "z1" and [m[0]["evidence_type"] for m in media] == ["scene_region_crop"]
    assert "clip_observation_id" not in ev["window"] and len(ev["action"]["scores"]) == 174
    fonly = sw.SceneWindow("cam01", frames, 0, 4_000_000_000)
    fonly.siglip, fonly.action, fonly.action_pts = list(win.siglip), win.action, win.action_pts
    fonly.todo = {None: "change"}
    assert sw._emit_window(v8, fonly, utc) == 1, "the unchanged zone is not sent"
    ev4, media4, embs4 = sent[-1]
    assert ev4["zone_id"] is None and [m[0]["evidence_type"] for m in media4] == ["frame"]
    both = sw.SceneWindow("cam01", frames, 0, 4_000_000_000)
    both.siglip, both.action, both.action_pts, both.clip = list(win.siglip), win.action, win.action_pts, win.clip
    both.todo, both.zones = {None: "change", "z1": "change"}, {"z1": dict(zres)}
    assert sw._emit_window(v8, both, utc) == 2
    (ev5, media5, _), (ev6, media6, _) = sent[-2:]
    assert [m[0]["evidence_type"] for m in media5] == ["clip"] and [m[0]["evidence_type"] for m in media6] == ["scene_region_crop"]
    assert ev6["window"]["clip_observation_id"] == ev5["observation_id"]
    for ev_, media_, embs_ in sent:
        for name, item in [("observation", ev_)] + [("evidence", m[0]) for m in media_] + [("embedding", e) for e in embs_]:
            errors = sorted(schema[name].iter_errors(item), key=str)
            assert not errors, f"{name}: {errors[0].message}"
    print("package check PASS (2026-12-07): changed zone only (crop, no clip), full frame only (frame, no clip), "
          "both with clip (zone points at it): all match the contract")
if len(sys.argv) > 3:  # 2026-12-17: one time rule for the window; a (re)connect burst never puts the window in the future
    from datetime import datetime
    T = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp()  # noqa: E731
    now = time.time_ns()
    burst = [(i * 200_000_000, now - 600_000_000 + i * 30_000_000, np.full((H, W, 3), i, dtype=np.uint8)) for i in range(20)]
    bw = sw.SceneWindow("cam01", burst, 0, 4_000_000_000)
    for i in sw.pick(20, 4):
        v = rng.normal(size=768).astype(np.float32)
        bw.siglip.append((burst[i][0], v / np.linalg.norm(v)))
    _, bw.action_pts = sw.action_crops(burst)
    bw.action = win.action
    sent.clear()
    assert sw._emit_window(v8, bw, utc) == 1
    bev, bmedia, bembs = sent[0]
    b0, b1 = T(bev["window"]["started_at"]), T(bev["window"]["ended_at"])
    last = burst[-1][1] / 1e9
    assert b1 <= time.time() and abs(b1 - last) < 0.25, (b1, last)  # ends at its last frame's arrival, never in the future
    caps = sorted(T(e["captured_at"]) for e in bembs) + [T(m[0]["captured_at"]) for m in bmedia]
    assert all(b0 <= c <= b1 for c in caps), "picture and vectors inside the window"
    span = T(bev["action"]["frames_ended_at"]) - T(bev["action"]["frames_started_at"])
    assert span > 2.5, f"action frames keep their video spacing ({span:.2f} s, not squeezed into the 0.6 s burst)"
    assert abs((b1 - b0) - 4.0) < 0.3 and T(bev["observed_at"]) == b1
    print("time check PASS (2026-12-17): burst after a (re)connect: window ends at its last frame, frames keep their "
          f"video spacing (action frames {span:.2f} s), nothing in the future")
print("SELFTEST PASS")
os._exit(0)
