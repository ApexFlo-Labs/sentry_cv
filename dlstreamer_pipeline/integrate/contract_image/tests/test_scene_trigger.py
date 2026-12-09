#!/usr/bin/env python3
"""Unit test of which scene windows are analysed/sent and which carry a clip. No models, no engine.
  2026-12-04: windows follow the camera's motion gate (gate open -> windows; gate quiet -> one every SCENE_QUIET_S).
  2026-12-07: after the gate, a picture-change check per scope (full frame / zone box); only changed scopes go, each
              scope still once every SCENE_QUIET_S; clips only on activity start / scene or action change since the
              last clip / SCENE_CLIP_MAX_GAP_S without one.
  2026-12-08: the first still window after a scope's change is sent once ("settle": the settled picture, no clip).
  2026-12-09: review fixes S1-S6 (clip reference only once sent, owed start clip, settle after a model error, boxes
              per window, fresh state for changed zones and restarted streams) and real pressure / settle-off checks.
python3 tests/test_scene_trigger.py"""
import os
import sys
import threading
from collections import deque
from pathlib import Path

import numpy as np

os.environ.setdefault("SCENE_WINDOWS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_windows as sw  # noqa: E402

fails = 0
H, W = 224, 398
STILL = np.full((H, W, 3), 90, np.uint8)
STILL[50:120, 60:160] = 30  # some structure


def check(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


def frames(t0, moving=None, n=20):
    """One 4 s window of 5 fps frames starting at wall time t0. moving = (x1, y1, x2, y2) normalized: a bright block
    that moves inside that box (else a still picture)."""
    out = []
    for i in range(n):
        f = STILL.copy()
        if moving:
            x1, y1, x2, y2 = int(moving[0] * W), int(moving[1] * H), int(moving[2] * W), int(moving[3] * H)
            bw, bh = max(4, (x2 - x1) // 3), max(4, (y2 - y1) // 3)
            x = x1 + (i * 7) % max(1, x2 - x1 - bw)
            f[y1:y1 + bh, x:x + bw] = 230
        out.append((int((t0 + i / 5) * 1e9), int((t0 + i / 5) * 1e9), f))
    return out


def windows(quiet_s=300, scopes=None):
    w = sw.Windows.__new__(sw.Windows)  # only the decision state: no ring, no models
    w.conf = {"quiet_s": quiet_s, "scopes": scopes if scopes is not None else {None: None}}
    w.stats = {k: 0 for k in ("triggered", "quiet_sent", "quiet_not_sent", "unchanged", "scopes_run", "scopes_unchanged",
                              "clip_start", "clip_scene", "clip_action", "clip_long", "clip_none", "settle")}
    w.active_real, w.quiet_total, w.quiet_rise_real = 0.0, None, 0.0
    w.last_sent, w.clip_ref, w.last_clip_real, w.last_clip_info, w.moving = {}, {}, -1e18, "", {}
    w.labels, w.clip_detail = [f"label{i}" for i in range(174)], ""
    w.slot, w.last_active_slot, w.start_pending = 0, -10**9, False
    w.cv, w.ref_lock, w.start_owed, w.name_ = threading.Condition(), threading.Lock(), False, "cam"
    w.resettle, w.reader_resets, w.model_resets = set(), set(), set()
    return w


def gate(w, open_, now):
    """The camera main loop's view of the gate: open = quiet count not rising."""
    w.quiet_total = (w.quiet_total or 0) + (0 if open_ else 10)
    w.quiet_rise_real = now - 10 if open_ else now
    w.gate_seen(w.quiet_total, now)


# --- the picture check itself
still = frames(0)
moving = frames(0, (0.1, 0.1, 0.5, 0.6))
check(f"change_fraction: still picture = {sw.change_fraction(still):.4f} (< {sw.CHANGE_AREA})",
      sw.change_fraction(still) < sw.CHANGE_AREA)
check(f"change_fraction: moving block = {sw.change_fraction(moving):.4f} (>= {sw.CHANGE_AREA})",
      sw.change_fraction(moving) >= sw.CHANGE_AREA)
check("change_fraction: zone elsewhere does not see it",
      sw.change_fraction(moving, (0.6, 0.6, 0.95, 0.95)) < sw.CHANGE_AREA)
check("change_fraction: zone around it sees it", sw.change_fraction(moving, (0.05, 0.05, 0.55, 0.65)) >= sw.CHANGE_AREA)

# --- full frame: gate + picture check + quiet clock
w = windows()
t = 10000.0
gate(w, True, t + 4)
first = w._plan(frames(t))  # gate open, still picture: the quiet clock has never run -> its first quiet window
check("first window, still picture: sent once as quiet", first == {None: "quiet"})
n_still = 0
for k in range(1, 76):  # 5 min of gate open (parked car / people still), picture still
    gate(w, True, t + 4 * k + 4)
    n_still += bool(w._plan(frames(t + 4 * k)))
check(f"gate open, picture still 5 min: 1 quiet window (got {n_still}), the rest unchanged", n_still == 1)
gate(w, True, t + 400)
check("gate open + picture changes: analysed for change", w._plan(frames(t + 396, (0.1, 0.1, 0.5, 0.6))) == {None: "change"})
gate(w, False, t + 404)
gate(w, False, t + 408)
check("gate open, then the picture stops changing: one settled window",
      w._plan(frames(t + 400)) == {None: "settle"})
check("still after the settled window: nothing", w._plan(frames(t + 404)) == {})
check("gate quiet but picture changes (e.g. flicker the gate ignores): not analysed (both must say yes)",
      w._plan(frames(t + 408, (0.1, 0.1, 0.5, 0.6))) == {})
n = sum(bool(w._plan(frames(t + 408 + 4 * k))) for k in range(150) if gate(w, False, t + 412 + 4 * k) or True)
check(f"gate quiet 10 min: one window per 5 min (got {n})", n == 2)

# --- zones: only the zone whose picture changed
Z = {None: None, "shutter": (0.05, 0.05, 0.55, 0.65), "door": (0.6, 0.6, 0.95, 0.95)}
w = windows(scopes=Z)
gate(w, True, t + 4)
w._plan(frames(t))  # first quiet windows of every scope
gate(w, True, t + 8)
plan = w._plan(frames(t + 4, (0.1, 0.1, 0.5, 0.6)))
check(f"movement inside the shutter zone: full frame + shutter analysed, door not ({plan})",
      plan == {None: "change", "shutter": "change"})
gate(w, True, t + 12)
plan = w._plan(frames(t + 8, (0.65, 0.65, 0.9, 0.9)))
check(f"movement moves to the door zone: door analysed, shutter sends its settled picture ({plan})",
      plan.get("door") == "change" and plan.get("shutter") == "settle")
gate(w, True, t + 16)
plan = w._plan(frames(t + 12, (0.65, 0.65, 0.9, 0.9)))
check(f"door still moving: door analysed, shutter nothing more ({plan})", plan.get("door") == "change" and "shutter" not in plan)

# --- SCENE_QUIET_S=0: no gate, no quiet window; still the picture check
w = windows(quiet_s=0)
check("SCENE_QUIET_S=0, still picture: nothing", w._plan(frames(t)) == {})
check("SCENE_QUIET_S=0, picture changes: analysed", w._plan(frames(t, (0.1, 0.1, 0.5, 0.6))) == {None: "change"})


# --- settle: once per change burst, also when the gate closes, never with SCENE_SETTLE off
w = windows()
gate(w, True, t + 4)
w._plan(frames(t))
seq = []
for k, mv in enumerate([1, 1, 1, 0, 0, 0, 1, 0, 0]):
    gate(w, bool(mv), t + 8 + 4 * k)
    seq.append(w._plan(frames(t + 4 + 4 * k, (0.1, 0.1, 0.5, 0.6) if mv else None)).get(None, "-"))
check(f"change x3, still x3, change, still x2 -> one settle after each burst ({seq})",
      seq == ["change", "change", "change", "settle", "-", "-", "change", "settle", "-"])
w.slot, w.last_active_slot = 10, 9
x = sw.SceneWindow.__new__(sw.SceneWindow)
x.todo, x.starts, x.zones, x.siglip, x.action, x.start_real = {None: "settle"}, False, {}, [], None, int(t * 1e9)
check("settled window: never a clip", w._clip_why(x) is None)


# --- clip rules
def win(todo, vec, top, score, slot_start=False, start=0.0):
    x = sw.SceneWindow.__new__(sw.SceneWindow)
    x.todo, x.starts, x.zones = todo, slot_start, {}
    x.siglip = [(0, vec)] if vec is not None else []
    a = np.full(174, (1 - score) / 173, np.float32)
    a[top] = score
    x.action, x.start_real = a, int(start * 1e9)
    return x


def unit(*v):
    v = np.array(v + (0,) * (8 - len(v)), np.float32)
    return v / np.linalg.norm(v)


w = windows()
A, B = unit(1, 0.1), unit(0.1, 1)
x = win({None: "change"}, A, 5, 0.1, slot_start=True, start=t)
check("activity starts: clip (start)", w._clip_why(x) == "start")
x.clip_commit = w._clip_refs(x)
check("S1 clip cut but its window not sent yet: the next window still compares with nothing (clip again)",
      w._clip_why(win({None: "change"}, A, 5, 0.1, start=t + 4)) == "scene")
w.commit_clip(x)  # the window went out
check("same scene, same weak action: no clip", w._clip_why(win({None: "change"}, A, 5, 0.1, start=t + 4)) is None)
check("same scene, a clear action that was already on the last clip: no clip",
      w._clip_why(win({None: "change"}, A, 5, 0.6, start=t + 8)) is None)
check("same scene, a NEW clear action: clip (action)", w._clip_why(win({None: "change"}, A, 9, 0.6, start=t + 12)) == "action")
check("same scene, a new but weak action: no clip", w._clip_why(win({None: "change"}, A, 9, 0.1, start=t + 12)) is None)
check("scene looks different (cos < CLIP_SIM): clip (scene)", w._clip_why(win({None: "change"}, B, 5, 0.1, start=t + 16)) == "scene")
check(f"activity goes on {sw.CLIP_MAX_GAP_S:g} s without a clip: clip (long)",
      w._clip_why(win({None: "change"}, A, 5, 0.1, start=t + sw.CLIP_MAX_GAP_S + 1)) == "long")
check("quiet window: never a clip", w._clip_why(win({None: "quiet"}, B, 9, 0.9, start=t + 2000)) is None)
w2 = windows()
check("a scope never on a clip yet (no start): clip (scene)", w2._clip_why(win({None: "change"}, A, 5, 0.1, start=t)) == "scene")

# --- start detection over window slots (reader thread) and pressure carry-over
w = windows()
starts = []
for k, act in enumerate([0, 1, 1, 1, 0, 1, 0, 0, 0, 1]):  # 0 = nothing / quiet, 1 = analysed for change
    w.slot += 1
    if act:
        starts.append(w.slot - w.last_active_slot > sw.CLIP_START_GAP)
        w.last_active_slot = w.slot
check(f"start = first active window after {sw.CLIP_START_GAP}+ windows without ({starts})",
      starts == [True, False, False, False, True])
# --- review fixes 2026-12-09
w = windows()
w.start_owed = True
check("S2 an owed start clip goes with the next active window", w._clip_why(win({None: "change"}, A, 5, 0.1, start=t)) == "start")
check("S2 ...but never with a quiet one", w._clip_why(win({None: "quiet"}, A, 5, 0.1, start=t)) is None)


def run_models(w, window, request=None, fail=False):
    """One pass of the real models thread on one window (no models; clip request stubbed)."""
    w.stopped = False
    w.conf.setdefault("clip", True)
    w.siglip, w.action, w.labels = None, None, [f"label{i}" for i in range(174)]
    w.stats.update({k: 0 for k in ("ms_clip", "analysed", "ms_window", "clips", "clip_failed") if k not in w.stats})
    if fail:
        class Boom:
            def embed(self, frame):
                raise RuntimeError("model error")
        w.siglip, w.conf["siglip_n"] = Boom(), 1
    w._request_clip = request or (lambda win: None)
    out = []

    def hand_over(win):
        out.append(win)
        w.stopped = True
    w._hand_over = hand_over
    w.pending = window
    w._models()
    return out[0]


def real_window(todo, t0, starts=False, moving=None):
    x = sw.SceneWindow("cam", frames(t0, moving), int(t0 * 1e9), int((t0 + 4) * 1e9))
    x.todo, x.starts, x.boxes = todo, starts, {None: None}
    return x


w = windows()
x = run_models(w, real_window({None: "change"}, t, starts=True))
check(f"S2 start window, clip request fails: start clip owed ({x.clip_why}, owed {w.start_owed})",
      x.clip_why == "start" and x.clip is None and w.start_owed)
x = run_models(w, real_window({None: "change"}, t + 4), request=lambda win: (b"mp4", 0, 1, 2, 2))
check(f"S2 next active window gets the start clip ({x.clip_why}), owed cleared ({w.start_owed})",
      x.clip_why == "start" and x.clip is not None and not w.start_owed)

w = windows()
gate(w, True, t + 4)
w._plan(frames(t))
gate(w, True, t + 8)
w._plan(frames(t + 4, (0.1, 0.1, 0.5, 0.6)))
gate(w, False, t + 12)
todo = w._plan(frames(t + 8))
check("S3 (setup) the still window after the change is the settle", todo == {None: "settle"})
x = run_models(w, real_window(todo, t + 8), fail=True)
check(f"S3 model error on the settle window: reported skipped ({x.status})", x.status == "skipped_pressure")
w2 = windows()
gate(w2, True, t + 4)
w2._plan(frames(t))
gate(w2, True, t + 8)
w2._plan(frames(t + 4, (0.1, 0.1, 0.5, 0.6)))
gate(w2, False, t + 12)
todo = w2._plan(frames(t + 8))
run_models(w2, real_window(todo, t + 8), fail=True)
check("S3 settle re-sent after the model error", w2._plan(frames(t + 12)) == {None: "settle"})

w = windows(scopes={None: None, "door": (0.6, 0.6, 0.95, 0.95)})
gate(w, True, t + 4)
w._plan(frames(t))
gate(w, True, t + 8)
check("S5 (setup) door already had its quiet window: nothing now", "door" not in w._plan(frames(t + 4)))
w.conf["scopes"] = {None: None, "door": (0.1, 0.1, 0.5, 0.6)}
w.reset_scopes({"door"})
w.clip_ref["door"] = (None, 3)
gate(w, True, t + 12)
check("S5 door box moved by a revision: the new box gets its first (quiet) window", w._plan(frames(t + 8)).get("door") == "quiet")
w.pending = None
run_models(w, real_window({None: "quiet"}, t + 12))
check("S5 ...and no clip comparison with the old box", "door" not in w.clip_ref)

w = windows()
w.slot, w.last_active_slot, w.clip_ref[None] = 50, 49, (A, 5)
w._new_stream()
check("S6 stream restart: the next active window is a start", w.slot - w.last_active_slot > sw.CLIP_START_GAP)
run_models(w, real_window({None: "quiet"}, t))
check("S6 ...and clip references of the old stream are gone", not w.clip_ref)


def closer(w, quiet_s=300):
    w.conf.update({"window_s": 4, "interval_s": 4})
    w.frames, w.win_start, w.pending, w.done = deque(), None, None, __import__("queue").Queue()
    w.stats.update({k: 0 for k in ("windows", "frames", "gaps", "skipped_busy")})
    return w


def feed(w, fr):
    for f in fr:
        w.frames.append(f)
        if w.win_start is None:
            w.win_start = f[0]
        w._close_windows(f[0])


# T1: the real window closer under pressure (models busy): skipped window's start and settle carried over
w = closer(windows())
gate(w, True, t + 4)
feed(w, frames(t, n=21))  # first window (quiet, the models take it)
w.pending = "busy"
gate(w, True, t + 8)
feed(w, frames(t + 4, (0.1, 0.1, 0.5, 0.6), n=21)[1:])  # activity starts while the models are busy
skipped = w.done.get_nowait()
check(f"T1 busy models: the start window is reported skipped ({skipped.status}), its start carried ({w.start_pending})",
      skipped.status == "skipped_pressure" and skipped.starts and w.start_pending)
w.pending = None
gate(w, True, t + 12)
feed(w, frames(t + 8, (0.1, 0.1, 0.5, 0.6), n=21)[1:])
check("T1 the next active window is the start", w.pending is not None and w.pending.starts and not w.start_pending)

# T1b: a gap in the stream counts as windows without activity (S6)
w = closer(windows())
w.last_active_slot = 0
gate(w, True, t + 4)
feed(w, frames(t, (0.1, 0.1, 0.5, 0.6), n=21))
w.last_active_slot, w.pending = w.slot, None  # the models finished the first window
gate(w, True, t + 64)
feed(w, frames(t + 60, (0.1, 0.1, 0.5, 0.6), n=21))
active = [x for x in [w.pending] + list(w.done.queue) if x is not None and "change" in x.todo.values()]
check(f"S6 a 60 s gap: the first active window after it is a start (slot {w.slot}, starts {[x.starts for x in active]})",
      len(active) == 1 and (active[0].starts or w.start_pending))

# T2: SCENE_SETTLE=0 really sends no settle
saved, sw.SETTLE = sw.SETTLE, False
w = windows()
gate(w, True, t + 4)
w._plan(frames(t))
gate(w, True, t + 8)
w._plan(frames(t + 4, (0.1, 0.1, 0.5, 0.6)))
gate(w, False, t + 12)
check("T2 SCENE_SETTLE=0: no settled window after the change", w._plan(frames(t + 8)) == {})
sw.SETTLE = saved
print("FAILED", fails) if fails else print("ALL PASS")
sys.exit(1 if fails else 0)
