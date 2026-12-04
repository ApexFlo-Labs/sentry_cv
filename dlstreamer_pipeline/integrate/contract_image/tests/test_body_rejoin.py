"""Unit test of tracking_patch.py REID_MISSING (_body_rejoin / _take_over) on the dry-patched v8_events.py.
No models: fake presences with chosen body vectors. Run: python3 test_body_rejoin.py <patched integrate dir>"""
import sys
import types

import numpy as np

sys.path.insert(0, sys.argv[1] + "/v8code")
from pipeline import v8_events as ve  # noqa: E402

P = ve.V8EventPipeline


def unit(*v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def person(pid, track, box, vec, last_seen, lost=False, confirmed=True, face_mem=None):
    st = {"id": pid, "kind": "person", "track_key": ("person", track), "track_id": track, "box": box,
          "body_vector": vec, "last_seen": last_seen, "lost": lost, "confirmed": confirmed, "frame_size": (1920, 1080)}
    if face_mem:
        st["face_mem"] = face_mem
    return st


class Fake:
    _body_rejoin = P._body_rejoin
    _take_over = P._take_over
    _presence_timeouts = P._presence_timeouts
    _recovery_distance_limit = P._recovery_distance_limit
    _center = staticmethod(P._center)
    _box_size = staticmethod(P._box_size)

    def __init__(self, people):
        self.presences = {p["id"]: p for p in people}
        self.tracks = {p["track_key"]: p for p in people}
        self.telemetry = None
        self.policy = types.SimpleNamespace(section=lambda *a: {"unobserved_after_seconds": 5.0,
                                                                "ended_unknown_after_seconds": 18.0,
                                                                "max_distance_px": 320.0})


BOX = (480, 500, 590, 740)          # chair-sized box, 1920x1080
NEAR = (485, 505, 592, 742)
FAR = (1500, 100, 1600, 330)
A, B = unit(1, 0, 0), unit(0, 1, 0)
now = 100.0
fails = 0


def check(name, got, want):
    global fails
    ok = got is want
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


# 1. missing (not lost) 1 s, same spot, same look -> joins (the chair / flicker case)
old = person("p-old", "7", BOX, A, now - 1.0)
f = Fake([old])
new = {"id": "p-new"}
check("missing 1 s, same spot, same vector -> join", f._body_rejoin(new, NEAR, A, None, now, set()), old)
# 2. lost 8 s -> joins too
old = person("p-old", "7", BOX, A, now - 8.0, lost=True)
check("lost 8 s -> join", Fake([old])._body_rejoin(new, NEAR, A, None, now, set()), old)
# 3. other look -> no join
check("different vector -> no join", Fake([person("p-old", "7", BOX, A, now - 1)])._body_rejoin(new, NEAR, B, None, now, set()), None)
# 4. far away -> no join
check("far away -> no join", Fake([person("p-old", "7", FAR, A, now - 1)])._body_rejoin(new, NEAR, A, None, now, set()), None)
# 5. still visible this frame (its track active) -> no join
check("old track still active -> no join", Fake([person("p-old", "7", BOX, A, now)])._body_rejoin(new, NEAR, A, None, now, {("person", "7")}), None)
# 6. ended (missing 30 s > 18 s) -> no join
check("missing 30 s (ended) -> no join", Fake([person("p-old", "7", BOX, A, now - 30)])._body_rejoin(new, NEAR, A, None, now, set()), None)
# 7. two equally good candidates -> no join (ambiguous)
a2 = unit(1, 0.01, 0)
f = Fake([person("p1", "7", BOX, A, now - 1), person("p2", "8", NEAR, a2, now - 1)])
check("two near-equal candidates -> no join", f._body_rejoin(new, NEAR, A, None, now, set()), None)
# 8. not confirmed old presence -> no join
check("unconfirmed old -> no join", Fake([person("p-old", "7", BOX, A, now - 1, confirmed=False)])._body_rejoin(new, NEAR, A, None, now, set()), None)
# 9. face veto: body matches, face clearly someone else
fm = [(0.9, unit(1, 0, 0, 0))]
face = types.SimpleNamespace(embedding=[0, 1, 0, 0])
check("face says another person -> no join", Fake([person("p-old", "7", BOX, A, now - 1, face_mem=fm)])._body_rejoin(new, NEAR, A, face, now, set()), None)
# 10. take over: new presence removed, old continues under the new track; missing -> silent (no recovered)
old = person("p-old", "7", BOX, A, now - 1)
f = Fake([old])
new = {"id": "p-new", "kind": "person"}
f.presences["p-new"] = new
f.tracks[("person", "9")] = new
rec = f._take_over(new, old, ("person", "9"), "9")
ok = rec is None and "p-new" not in f.presences and f.tracks[("person", "9")] is old and ("person", "7") not in f.tracks and old["track_id"] == "9"
fails += not ok
print(("PASS " if ok else "FAIL ") + "take over (missing): silent, old presence continues on the new track")
old = person("p-old", "7", BOX, A, now - 8, lost=True)
f = Fake([old])
f.presences["p-new"] = new
rec = f._take_over(new, old, ("person", "9"), "9")
fails += rec != "7"
print(("PASS " if rec == "7" else "FAIL ") + "take over (lost): presence_recovered from track 7")
print("FAILED", fails) if fails else print("ALL PASS")
sys.exit(1 if fails else 0)
