#!/usr/bin/env python3
"""Unit test of scene windows following the motion gate (user decision 2026-12-04): Windows.gate_seen / _wanted.
Gate open (motion, inference runs) -> every window; gate quiet -> one window every SCENE_QUIET_S.
No models, no engine.   python3 tests/test_scene_trigger.py"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SCENE_WINDOWS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_windows as sw  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


def windows(quiet_s=60):
    w = sw.Windows.__new__(sw.Windows)  # only the decision state: no ring, no models
    w.conf = {"quiet_s": quiet_s}
    w.stats = {"triggered": 0, "quiet_sent": 0, "quiet_not_sent": 0}
    w.active_real, w.last_quiet_real, w.quiet_total, w.quiet_rise_real = 0.0, -1e18, None, 0.0
    return w


def run(w, seconds, quiet_per_s, t0):
    """Feed the main loop's view for `seconds` (10 loop passes per second; the engine publishes the quiet count once a
    second) and close a window every 4 s; returns how many windows were wanted."""
    total = w.quiet_total or 0
    wanted = 0
    for i in range(int(seconds * 10)):
        now = t0 + i / 10
        if i % 10 == 0:
            total += quiet_per_s
        w.gate_seen(total, now)
        if i % 40 == 39:  # a window [now-4, now] closes
            wanted += w._wanted(now - 4)
    return wanted


w = windows()
t = 1000.0
check("gate quiet 2 min (10 quiet frames/s): 2 of 30 windows (one per 60 s)", run(w, 120, 10, t) == 2)
check("gate opens (quiet count stops rising): every window again (15 of 15 in 60 s, after 2.5 s)", run(w, 60, 0, t + 120) >= 14)
n_after = run(w, 56, 10, t + 180)
print(f"     (windows wanted in the 56 s after the gate closed: {n_after})")
check("gate quiet again: only the window that still saw the open gate, then none for 60 s", n_after == 1)
w2 = windows()
check("no gate (MOTION_GATE=0 -> None): every window", sum(w2._wanted(t + 4 * i) for i in range(1)) == 1 and
      all((w2.gate_seen(None, t + 4 * i), w2._wanted(t + 4 * i - 0.5))[1] for i in range(1, 20)))
w5 = windows(sw.QUIET_S)
check(f"image default {sw.QUIET_S:g} s: gate ON 20 min -> 4 windows (one per 5 min)", sw.QUIET_S == 300 and run(w5, 1200, 10, t) == 4)
w3 = windows(0)
check("SCENE_QUIET_S=0: every window even with the gate quiet", run(w3, 60, 10, t) == 15)
print("FAILED", fails) if fails else print("ALL PASS")
sys.exit(1 if fails else 0)
