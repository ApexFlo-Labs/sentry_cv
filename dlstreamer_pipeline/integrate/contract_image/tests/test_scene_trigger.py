#!/usr/bin/env python3
"""Unit test of the triggered scene windows (user decision 2026-12-04): scene_windows.trigger_kinds / active_now /
Windows._wanted. No models, no engine.   python3 tests/test_scene_trigger.py"""
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("SCENE_WINDOWS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_windows as sw  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


B = [{"app": "person_presence", "use_case_id": "pp", "object_types": ["person"]},
     {"app": "vehicle_presence", "use_case_id": "vp", "object_types": ["vehicle"]},
     {"app": "scene_search", "use_case_id": "s", "scene_trigger_use_case_ids": ["pp"]}]
check("trigger kinds from scene_trigger_use_case_ids", sw.trigger_kinds(B) == {"person"})
check("no trigger use cases -> person and vehicle", sw.trigger_kinds([{"app": "scene_search"}]) == {"person", "vehicle"})

v8 = types.SimpleNamespace(presences={"a": {"kind": "vehicle", "confirmed": True, "lost": False}})
check("vehicle present but trigger is person -> not active", not sw.active_now(v8, {"person"}))
v8.presences["b"] = {"kind": "person", "confirmed": False, "lost": False}
check("unconfirmed person -> not active", not sw.active_now(v8, {"person"}))
v8.presences["c"] = {"kind": "person", "confirmed": True, "lost": True}
check("lost person -> not active", not sw.active_now(v8, {"person"}))
v8.presences["d"] = {"kind": "person", "confirmed": True, "lost": False}
check("confirmed, seen person -> active", sw.active_now(v8, {"person"}))


def windows(quiet_s):
    w = sw.Windows.__new__(sw.Windows)  # only the decision state, no ring / models
    w.conf = {"quiet_s": quiet_s}
    w.stats = {"triggered": 0, "quiet_sent": 0, "quiet_not_sent": 0}
    w.active_real, w.last_quiet_real = 0.0, -1e18
    return w


w = windows(60)
t0 = 1000.0
sent = [w._wanted(t0 + 4 * i) for i in range(30)]  # 2 min of quiet 4 s windows
check("quiet: one window per 60 s (2 of 30 in 2 min)", sum(sent) == 2 and sent[0] and sent[15])
w.active_real = t0 + 4 * 30 + 2  # someone appears 2 s into the next window
check("activity during the window -> sent", w._wanted(t0 + 4 * 30))
check("activity < 1 s before the window -> sent", w._wanted(t0 + 4 * 30 + 2.5))
check("activity ended 6 s ago and quiet window sent recently -> not sent", not w._wanted(t0 + 4 * 30 + 8))
w0 = windows(0)
check("SCENE_QUIET_S=0 -> every window", all(w0._wanted(t0 + 4 * i) for i in range(10)))
print("FAILED", fails) if fails else print("ALL PASS")
sys.exit(1 if fails else 0)
