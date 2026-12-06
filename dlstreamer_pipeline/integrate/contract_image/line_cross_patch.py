#!/usr/bin/env python3
"""Line crossing that does not lose slow crossings (user 2026-12-06: "we won't lose entries and exits"; entry/exit
counts = people/vehicle_entry_exit_counts = line_cross events).

Her V8 _lines saved each frame's feet point as the "previous point" BEFORE checking it, and then dropped the crossing
when the step was < 2% of the frame or either point was within 0.5% of the line. The crossing frame was dropped and
the next frame found both points on the same side, so the crossing was never counted. The higher the frame rate, the
smaller each step: a normal walk (1-1.5% of the frame per frame) or a frame landing on the line lost the crossing
(tests/probe_line_cross.py: 0 of 1).

Now (hysteresis, the usual counting-line rule): a point within LINE_BAND (1% of the frame, perpendicular) of the line
is ignored and does not replace the remembered side; a crossing is counted when the point is clearly on one side and
later clearly on the other - the same 2% of the frame in total that V8 asked for, measured across the line instead of
per frame. Kept from V8: the crossing must pass between the line's two end points, at most one crossing per presence
and line every 10 s, direction mapping, event, evidence, scene trigger. The remembered side keeps V8's format
(side, point, time). Applied after tracking_patch.py; every replacement must match exactly once, or the build stops.

    line_cross_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path

from patchlib import patch

V8 = Path(sys.argv[1]) / "v8code" / "pipeline" / "v8_events.py"
patch(V8, [
    ('''                key = (binding["use_case_id"], line_id)
                prior = state["line_state"].get(key)
                state["line_state"][key] = (side, point, now)
                if prior is None or abs(side) < .005 or abs(prior[0]) < .005 or prior[0] * side >= 0:
                    continue
                if math.dist(point, prior[1]) < .02 or now - state.get("last_cross", {}).get(key, 0) < 10:
                    continue
''',
     '''                key = (binding["use_case_id"], line_id)
                # line_cross_patch.py: hysteresis - within 1% of the frame (perpendicular) of the line: ignored, the
                # remembered side stays; a crossing = clearly on one side, later clearly on the other
                if abs(side) < .01 * math.dist(a, b):
                    continue
                prior = state["line_state"].get(key)
                state["line_state"][key] = (side, point, now)
                if prior is None or prior[0] * side > 0:
                    continue
                if now - state.get("last_cross", {}).get(key, 0) < 10:
                    continue
'''),
])
