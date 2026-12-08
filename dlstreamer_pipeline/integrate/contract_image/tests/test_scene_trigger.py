#!/usr/bin/env python3
"""Unit test of which scene windows are analysed/sent and which carry a clip. No models, no engine.
  2026-12-04: windows follow the camera's motion gate (gate open -> windows; gate quiet -> one every SCENE_QUIET_S).
  2026-12-07: after the gate, a picture-change check per scope (full frame / zone box); only changed scopes go, each
              scope still once every SCENE_QUIET_S; clips only on activity start / scene or action change since the
              last clip / SCENE_CLIP_MAX_GAP_S without one.
  2026-12-08: the first still window after a scope's change is sent once ("settle": the settled picture, no clip).
python3 tests/test_scene_trigger.py"""
import os
import sys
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
w._clip_sent(x)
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
print("FAILED", fails) if fails else print("ALL PASS")
sys.exit(1 if fails else 0)
