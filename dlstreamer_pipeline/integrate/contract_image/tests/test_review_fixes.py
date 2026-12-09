#!/usr/bin/env python3
"""Unit test of the V8 event fixes of review_fixes_patch.py (2026-12-09): F5, F26, B2, B3, B5, B9. No models, no engine:
her V8EventPipeline with its constructor bypassed and _persist/_event capturing what would be sent.
    python3 tests/test_review_fixes.py <patched integrate dir>
    python3 tests/test_review_fixes.py <integrate dir without review_fixes_patch.py> --before   (shows the old faults)"""
import sys

sys.path.insert(0, sys.argv[1] + "/v8code")
from pipeline.v8_events import V8EventPipeline  # noqa: E402

BEFORE = "--before" in sys.argv
fails = 0


def check(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


class V8(V8EventPipeline):
    def __init__(self, bindings, zones=(), camera_id="cam1"):
        self.camera_id, self.sent = camera_id, []
        self.config = {"config_revision": 1, "deployment_id": "d", "bindings": bindings,
                       "geometry": {"zones": list(zones), "counting_lines": []}}
        self.bindings, self.zones, self.lines = list(bindings), {z["id"]: z for z in zones}, {}
        self.presences, self.hazards, self.counts, self.last_scene, self.face_candidates = {}, {}, {}, {}, {}
        self.last_health, self.health_state, self.last_reliable_at = 0.0, "healthy", 1000.0
        self.unavailable_reason = "none"
        self.frame_base = camera_id
        self.session_id, self.tracks = "s", {}

    def _event(self, event_type, now, frame_id, use_case_id=None, **fields):
        return {"event_type": event_type, "use_case_id": use_case_id, **fields}

    def _persist(self, event, evidence=(), embeddings=()):
        self.sent.append(event)

    def _flush_face_candidates(self, now):
        pass

    def _retire_gait_state(self):
        pass

    def revise(self, bindings, zones=()):
        cfg = dict(self.config, config_revision=self.config["config_revision"] + 1, bindings=bindings,
                   geometry={"zones": list(zones), "counting_lines": []})
        self.reconfigure({"analytics": {"v8_events": {"v8": cfg}}})


ANPR = {"use_case_id": "anpr-1", "app": "anpr", "scope": "full_frame", "geometry_ids": [], "object_types": ["vehicle"]}
IDENT = {"use_case_id": "id-1", "app": "person_identity", "scope": "full_frame", "geometry_ids": [], "object_types": ["person"]}
VP = {"use_case_id": "vp-1", "app": "vehicle_presence", "scope": "geometry", "geometry_ids": ["z1"], "object_types": ["vehicle"]}
FIRE = {"use_case_id": "fire-1", "app": "fire_smoke", "scope": "full_frame", "geometry_ids": [], "object_types": []}
Z1 = {"id": "z1", "poly": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
Z2 = {"id": "z2", "poly": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}


def presence(owner, box=(1500, 500, 1700, 700)):
    return {"id": "p1", "track_id": "7", "kind": "vehicle", "owner": owner, "confirmed": True, "lost": False,
            "last_seen": 999.0, "first_seen": 990.0, "episodes": {}, "zone_state": {}, "zone_votes": {},
            "line_state": {}, "last_cross": {}, "box": box, "frame_size": (1920, 1080), "plate_attempts": {},
            "plates": {}, "plate_outcomes": set()}


# B2: an anpr- or identity-owned presence gets its lifecycle facts
for owner in (ANPR, IDENT):
    ok = V8EventPipeline._lifecycle_enabled({"owner": owner})
    check(f"B2 lifecycle facts for a presence owned by {owner['app']}", ok)

# B9: owner stays while its binding is enabled (subject left the zone, unrelated revision)
v = V8([VP, ANPR], [Z1])
v.presences["p1"] = presence(VP)  # box at x=0.83: outside z1 now
v.revise([VP, ANPR, FIRE], [Z1])
check(f"B9 owner kept while its binding stays enabled (owner now {(v.presences['p1']['owner'] or {}).get('use_case_id')})",
      (v.presences["p1"]["owner"] or {}).get("use_case_id") == "vp-1")
v.revise([ANPR], [Z1])
check(f"B9 owner disabled by the revision -> reselected ({(v.presences['p1']['owner'] or {}).get('use_case_id')})",
      (v.presences["p1"]["owner"] or {}).get("use_case_id") == "anpr-1")

# B5: removed ANPR use case -> its open attempt is gone (no plate_outcome for it)
v = V8([ANPR, VP], [Z1])
v.presences["p1"] = presence(VP)
v.presences["p1"]["plate_attempts"]["anpr-1"] = {"started": 0.0, "candidates": [], "seen_ocr_observations": set()}
v.revise([VP], [Z1])
check("B5 removed ANPR use case: its open plate attempt is dropped", "anpr-1" not in v.presences["p1"]["plate_attempts"])

# B3: a zone edit keeps an open fire episode, so it can still be cleared
v = V8([FIRE, VP], [Z1])
v.hazards[("fire-1", None, "fire")] = {"positive_samples": [(1, .9)], "last_bbox": (1, 1, 2, 2), "negative_started": None,
                                       "negative_count": 0, "last_evaluated_at": 1.0, "episode": "ep-1"}
v.hazards[("fire-1", None, "smoke")] = {"positive_samples": [], "last_bbox": None, "negative_started": None,
                                        "negative_count": 0, "last_evaluated_at": 1.0, "episode": None}
v.revise([FIRE, VP], [Z1, Z2])
kept = v.hazards.get(("fire-1", None, "fire")) or {}
check(f"B3 zone edit: open fire episode kept ({kept.get('episode')}), counters restarted",
      kept.get("episode") == "ep-1" and kept.get("positive_samples") == [])
v.revise([VP], [Z1, Z2])
check("B3 fire use case removed: its episodes go", not v.hazards)

# F5: camera_health repeated while unavailable
v = V8([VP], [Z1])
v.camera_status("unavailable", "stream_disconnected")
t0 = len([e for e in v.sent if e["event_type"] == "camera_health"])
tick = getattr(v, "health_tick", lambda now: None)
start = v.last_health
tick(start + 10)
n10 = len([e for e in v.sent if e["event_type"] == "camera_health"])
tick(start + 31)
tick(start + 62)
n = len([e for e in v.sent if e["event_type"] == "camera_health"])
check(f"F5 while unavailable: nothing at +10 s ({n10 - t0}), one more at +31 s and +62 s ({n - n10})",
      n10 == t0 and n - n10 == 2)
last = [e for e in v.sent if e["event_type"] == "camera_health"][-1]
check(f"F5 the repeat says unavailable with the reason ({last.get('state')}, {last.get('reason')})",
      last.get("state") == "unavailable" and last.get("reason") == "stream_disconnected")
v.camera_status("healthy", "none")
before = len(v.sent)
tick(10 ** 9)
check("F5 healthy again: health_tick sends nothing (frames drive the heartbeat)", len(v.sent) == before)

# F26: frame ids within 200 characters
src = open(sys.argv[1] + "/v8code/pipeline/v8_events.py").read()
check("F26 no frame id is built from the raw camera id any more", 'f"{self.camera_id}:' not in src)
v = V8([VP], [Z1], camera_id="c" * 200)
exec_ns = {"hashlib": __import__("hashlib"), "self": v}
line = next((l.strip() for l in src.splitlines() if l.strip().startswith("self.frame_base = (")), None)
if line:
    body = src[src.index("self.frame_base = ("):]
    body = body[:body.index(")\n") + 1]
    exec(body, exec_ns)
fid = f"{v.frame_base}:hazard:123456789"
check(f"F26 a 200-char camera id gives a {len(fid)}-char hazard frame id (<= 200)", len(fid) <= 200)

print(("before the fix: " if BEFORE else "") + (f"FAILED {fails}" if fails else "ALL PASS"))
sys.exit(0 if BEFORE else int(fails > 0))
