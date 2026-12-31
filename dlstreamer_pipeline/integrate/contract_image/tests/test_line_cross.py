#!/usr/bin/env python3
"""Unit test of line crossing (line_cross_patch.py) on V8's own _lines, no models: a feet point walks across the
counting line and we count the line_cross events.
    python3 tests/test_line_cross.py <patched integrate dir>       (dry patch: all must PASS)
    python3 tests/test_line_cross.py <her integrate dir> --before  (her original: shows which walks lose the crossing)"""
import random
import sys

sys.path.insert(0, sys.argv[1] + "/v8code")
from pipeline.v8_events import V8EventPipeline  # noqa: E402

BEFORE = "--before" in sys.argv


class Fake:
    _lines = V8EventPipeline._lines

    def __init__(self, a=(0.05, 0.5), b=(0.95, 0.5)):
        self.bindings = [{"app": "people_entry_exit_counts", "object_types": ["person"], "use_case_id": "uc",
                          "geometry_ids": ["line-1"]}]
        self.lines = {"line-1": {"a": a, "b": b, "direction_mapping": {"left_to_right": "out", "right_to_left": "in"}}}
        self.sent = []

    def _event(self, kind, now, frame_id, uc, **k):
        return {"observation_id": str(len(self.sent)), "direction": k["direction"]}

    def _evidence(self, *a):
        return [{"evidence_id": "e"}]

    def _persist(self, event, evidence):
        self.sent.append(event["direction"])
        return True

    def _trigger_scene(self, *a):
        pass


class Packet:
    class frame:  # only .shape is read
        shape = (1080, 1920, 3)


def walk(points, fps=10, fake=None):
    f = fake or Fake()
    state = {"line_state": {}, "kind": "person", "id": "p", "track_id": "1"}
    for i, p in enumerate(points):
        f._lines(Packet, state, p, 1000 + i / fps, i)
    return f.sent


def line_y(y0, y1, step, x=0.5):
    n = max(1, round(abs(y1 - y0) / step))
    return [(x, y0 + (y1 - y0) * i / n) for i in range(n + 1)]


random.seed(1)
jitter_on_line = [(0.5, 0.5 + random.uniform(-0.008, 0.008)) for _ in range(200)]  # stands on the line, box jitter
noisy_walk = [(x, y + random.uniform(-0.006, 0.006)) for x, y in line_y(0.30, 0.70, 0.01)]
cases = [
    ("fast walk down, 5% of the frame per frame", line_y(0.32, 0.72, 0.05), ["out"]),
    ("normal walk down, 1.5% per frame", line_y(0.30, 0.70, 0.015), ["out"]),
    ("slow walk down, 1% per frame", line_y(0.30, 0.70, 0.01), ["out"]),
    ("very slow walk up, 0.3% per frame", line_y(0.70, 0.30, 0.003), ["in"]),
    ("a frame lands right on the line", [(0.5, y) for y in (0.40, 0.45, 0.498, 0.55, 0.60)], ["out"]),
    ("whole line in one frame (low fps)", [(0.5, 0.40), (0.5, 0.60)], ["out"]),
    ("slow walk with box jitter (+-0.6%)", noisy_walk, ["out"]),
    ("stands on the line, box jitter +-0.8%: no crossing", jitter_on_line, []),
    ("walks up to the line and back: no crossing", line_y(0.30, 0.497, 0.01) + line_y(0.497, 0.30, 0.01), []),
    ("passes beside the line's end: no crossing", [(0.98, y) for _, y in line_y(0.30, 0.70, 0.01)], []),
    ("down, stays, back up within 10 s: one crossing", line_y(0.30, 0.70, 0.02) + line_y(0.70, 0.30, 0.02), ["out"]),
    ("down, waits 15 s, back up: two crossings",
     line_y(0.30, 0.70, 0.02) + [(0.5, 0.70)] * 150 + line_y(0.70, 0.30, 0.02), ["out", "in"]),
]
fails = 0
for name, pts, want in cases:
    got = walk(pts)
    ok = got == want
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name:52} sent {got} want {want}")
print(("before the fix: " if BEFORE else "") + (f"FAILED {fails}" if fails else "ALL PASS"))
sys.exit(0 if BEFORE else int(fails > 0))
