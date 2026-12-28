"""Hospital on the rules thread (V9-hos design 5.3-5.8, 8): scheduling, fall events, role, live changes."""
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from hos_worker import HosResult
from hospital import Hospital

W, H = 1920, 1080
DT = 0.125
UP = (100, 100, 140, 300)
DOWN = (60, 260, 260, 320)
LEFT = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
RIGHT = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]


def utc(v):
    return datetime.fromtimestamp(v, timezone.utc).isoformat().replace("+00:00", "Z")


class FakePipeline:
    def __init__(self, bindings, zones=None, accept=True):
        self.bindings, self.zones = bindings, zones or {}
        self.config = {"deployment_id": "d", "config_revision": 1}
        self.camera_id, self.session_id = "cam", "s"
        self.tracks, self.persisted, self.accept = {}, [], accept
        self._hospital = None

    def _event(self, event_type, now, frame_id, use_case_id=None, **fields):
        event = {"schema_version": "9.0", "observation_id": str(uuid.uuid4()), "camera_id": self.camera_id,
                 "use_case_id": use_case_id, "event_type": event_type, "observed_at": utc(now),
                 "source_frame_id": frame_id, **fields}
        if self._hospital is not None and self._hospital.active:
            event.update(self._hospital.role_fields(fields.get("presence_id")))
        return event

    def _evidence(self, event, frame_id, image, kind, bounds, frame_shape, now, *, content_key=None):
        return ({"evidence_id": str(uuid.uuid4()), "observation_id": event["observation_id"], "evidence_type": kind,
                 "source_frame_id": frame_id, "source_bbox_normalized": None, "captured_at": utc(now),
                 "width": int(image.shape[1]), "height": int(image.shape[0])}, b"jpeg")

    def _persist(self, event, evidence=(), embeddings=()):
        accepted = self.accept(event) if callable(self.accept) else self.accept
        self.persisted.append((event, list(evidence), accepted))
        return accepted


class FakeWorker:
    def __init__(self):
        self.jobs, self.queued, self.generation = [], [], 0
        self.counters = {}

    def submit(self, job):
        self.jobs.append(job)

    def results(self):
        out, self.queued = self.queued, []
        return out

    def set_generation(self, g):
        self.generation = g


def fall_binding(scope="full_frame", zones=(), beds=None):
    b = {"use_case_id": "fall-1", "app": "fall_detection", "scope": scope, "geometry_ids": list(zones),
         "object_types": ["person"]}
    if beds is not None:
        b["bed_geometry_ids"] = list(beds)
    return b


def staff_binding(scope="full_frame", zones=()):
    return {"use_case_id": "staff-1", "app": "staff_classification", "scope": scope, "geometry_ids": list(zones),
            "object_types": ["person"]}


class Rig:
    def __init__(self, bindings, zones=None, frame=True, accept=True):
        self.p = FakePipeline(bindings, zones, accept)
        self.w = FakeWorker()
        self.holds, self.clock = [], [100.0]
        self.frame = np.zeros((H, W, 3), np.uint8) if frame else None
        self.h = Hospital(self.p, self.w, lambda: self.frame, self.holds.append, clock=lambda: self.clock[0])
        self.p._hospital = self.h
        self.n = 0

    def frame_at(self, t, people):
        """people: {track_id: box}; tracks are already confirmed by V8 (presence id = 'p<track>')."""
        dets = []
        for tid, box in people.items():
            self.p.tracks.setdefault(("person", str(tid)), {"id": f"p{tid}", "track_id": str(tid), "confirmed": True})
            dets.append(SimpleNamespace(bbox=list(box), class_name="pedestrian", metadata={"track_id": tid}))
        self.n += 1
        packet = SimpleNamespace(index=self.n, frame=np.empty((H, W, 0), np.uint8), analytics_state={"pts": self.n})
        self.clock[0] = 100.0 + t
        self.h.step(packet, dets, t, f"cam:{self.n}")

    def run(self, t0, t1, people):
        t = t0
        while t < t1 - 1e-9:
            self.frame_at(round(t, 3), people(t) if callable(people) else people)
            t += DT
        return round(t, 3)

    def events(self, kind=None):
        return [e for e, _, _ in self.p.persisted if kind is None or e["event_type"] == kind]


def test_no_hospital_bindings_is_inert():
    rig = Rig([{"use_case_id": "u", "app": "person_presence", "scope": "full_frame", "geometry_ids": [],
                "object_types": ["person"]}])
    assert rig.h.active is False
    rig.run(0, 2, {1: UP})
    assert rig.w.jobs == [] and rig.holds == [] and rig.p.persisted == []
    assert rig.h.role_fields("p1") == {}


def test_fall_in_zone_only():
    rig = Rig([fall_binding("geometry", ["z"])], {"z": {"id": "z", "poly": RIGHT}})
    rig.run(0, 2, {1: UP})                                  # bottom-centre x 120/1920: outside the right half
    assert [j for j in rig.w.jobs if j.subject == "p1"] == []  # (nobody tracked inside: the zone is swept, 12-28)
    rig.run(2, 4, {1: (1500, 100, 1540, 300)})
    assert any(j.kind == "fall_pose" for j in rig.w.jobs)


def fall_now(rig, t0=0.0):
    t = rig.run(t0, t0 + 2.0, {1: UP})
    return rig.run(t, t + 4.0, {1: DOWN})


def test_fall_event_fields_and_full_frame_evidence():
    rig = Rig([fall_binding()])
    fall_now(rig)
    evs = [(e, ev) for e, ev, _ in rig.p.persisted if e["event_type"] == "fall_detected"]
    assert len(evs) == 1
    e, evidence = evs[0]
    for key in ("fall_episode_id", "presence_id", "track_id", "use_case_id", "zone_id", "fall_type", "severity",
                "bed_context", "down_started_at", "bbox_normalized", "evidence_status"):
        assert key in e, key
    assert e["presence_id"] == "p1" and e["track_id"] == "1" and e["use_case_id"] == "fall-1"
    assert e["observed_at"] == utc(5.0) and e["down_started_at"] == utc(2.0)
    assert e["severity"] == "critical" and e["bed_context"] == "no_bed" and e["evidence_status"] == "attached"
    assert len(evidence) == 1 and evidence[0][0]["evidence_type"] == "frame"
    assert evidence[0][0]["source_bbox_normalized"] is None and e["evidence_ids"] == [evidence[0][0]["evidence_id"]]
    assert "role" not in e


def test_evidence_unavailable_status():
    rig = Rig([fall_binding()], frame=False)
    fall_now(rig)
    (e, evidence, _), = [x for x in rig.p.persisted if x[0]["event_type"] == "fall_detected"]
    assert e["evidence_status"] == "unavailable" and evidence == [] and "evidence_ids" not in e


def test_candidate_frame_used_when_confirmation_frame_gone():
    rig = Rig([fall_binding()])
    t = rig.run(0, 2.0, {1: UP})
    t = rig.run(t, 2.5, {1: DOWN})        # candidate: full frame copied
    rig.frame = None
    rig.run(t, 6.0, {1: DOWN})
    (e, evidence, _), = [x for x in rig.p.persisted if x[0]["event_type"] == "fall_detected"]
    assert e["evidence_status"] == "attached" and len(evidence) == 1
    meta = evidence[0][0]  # final review I9: the copy keeps its own frame id and capture time (not the confirmation's)
    assert meta["source_frame_id"] != e["source_frame_id"]
    assert meta["captured_at"] < e["observed_at"]


def test_recovery_only_after_accepted_detection():
    rig = Rig([fall_binding()], accept=lambda event: event["event_type"] != "fall_detected")
    t = fall_now(rig)
    rig.run(t, t + 4.0, {1: UP})
    assert rig.events("fall_recovered") == []
    rig = Rig([fall_binding()])
    t = fall_now(rig)
    rig.run(t, t + 4.0, {1: UP})
    (r,) = rig.events("fall_recovered")
    (d,) = rig.events("fall_detected")
    assert r["fall_episode_id"] == d["fall_episode_id"] and r["down_seconds"] > 0 and r["evidence_status"] == "attached"


def test_live_off_stops_requests_and_closes_episodes():
    rig = Rig([fall_binding()])
    t = fall_now(rig)
    rig.h.reconfigure([], {})
    assert rig.h.active is False
    rig.w.jobs.clear()
    t = rig.run(t, t + 4.0, {1: UP})
    assert rig.w.jobs == [] and rig.events("fall_recovered") == []
    old_generation = rig.w.generation - 1
    rig.h.reconfigure([fall_binding()], {})
    rig.w.queued.append(HosResult("fall_pose", "p1", t, old_generation))
    rig.run(t, t + 4.0, {1: UP})
    assert rig.events("fall_recovered") == []


def test_role_field_only_inside_staff_area():
    rig = Rig([staff_binding("geometry", ["z"])], {"z": {"id": "z", "poly": LEFT}})
    assert rig.h.active
    rig.run(0, 1.0, {1: (100, 100, 160, 400)})
    assert rig.h.role_fields("p1") == {"role": "unknown"}
    staff_jobs = [j for j in rig.w.jobs if j.kind == "staff"]
    assert staff_jobs and all(j.subject == "p1" for j in staff_jobs)
    rig.w.queued += [HosResult("staff", "p1", 0.1 * i, rig.w.generation, staff_prob=0.9) for i in range(3)]
    rig.run(1.0, 1.5, {1: (100, 100, 160, 400)})
    assert rig.h.role_fields("p1") == {"role": "staff", "role_confidence": 0.9}
    rig.run(1.5, 2.0, {1: (1500, 100, 1560, 400)})
    assert rig.h.role_fields("p1") == {}


def test_hold_called_while_person_watched():
    rig = Rig([fall_binding()])
    rig.run(0, 1.0, {1: UP})
    assert rig.holds and rig.holds[-1] >= rig.clock[0] + 0.9
    rig = Rig([fall_binding()])
    rig.run(0, 1.0, {})
    assert rig.holds == []


def test_pose_cadence():
    rig = Rig([fall_binding()])
    rig.run(0, 10.0, {1: UP})
    first = len([j for j in rig.w.jobs if j.kind == "fall_pose"])
    assert 18 <= first <= 22
    rig.run(10.0, 14.0, {1: UP})
    later = len([j for j in rig.w.jobs if j.kind == "fall_pose"]) - first
    assert 1 <= later <= 3
    rig.w.jobs.clear()
    rig.run(14.0, 15.0, {1: DOWN})
    assert len([j for j in rig.w.jobs if j.kind == "fall_pose"]) == 8


def test_lost_candidate_searched_and_found_lying():
    rig = Rig([fall_binding()])
    t = rig.run(0, 2.0, {1: UP})
    t = rig.run(t, 2.5, {1: DOWN})
    rig.w.jobs.clear()
    t2 = rig.run(t, t + 1.0, {})                           # detector lost the lying person
    search = [j for j in rig.w.jobs if j.pad == 0.5]
    assert 1 <= len(search) <= 3 and search[0].subject == "p1"


def test_pixels_gone_falls_back_then_unavailable():
    """Lazy pixels: _evidence marks a frame the engine no longer holds (_pixels_gone); the event never claims it."""
    rig = Rig([fall_binding()])
    real = rig.p._evidence

    def gone_for_current(event, frame_id, image, *a, **k):
        if image is rig.frame:
            return {"evidence_id": "x", "_pixels_gone": True}, None
        return real(event, frame_id, image, *a, **k)
    rig.p._evidence = gone_for_current
    fall_now(rig)
    (e, evidence, _), = [x for x in rig.p.persisted if x[0]["event_type"] == "fall_detected"]
    assert e["evidence_status"] == "attached" and len(evidence) == 1 and evidence[0][0].get("_pixels_gone") is None
    rig = Rig([fall_binding()])
    rig.p._evidence = lambda *a, **k: ({"evidence_id": "x", "_pixels_gone": True}, None)
    fall_now(rig)
    (e, evidence, _), = [x for x in rig.p.persisted if x[0]["event_type"] == "fall_detected"]
    assert e["evidence_status"] == "unavailable" and evidence == []


def test_lost_person_found_lying_by_searches_confirms_fall():
    """Final review I5: consecutive successful searches (every 0.5 s) of a lost, lying person add up to the 3 s."""
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = rig.run(0, 2.0, {1: UP})
    t = rig.run(t, 2.5, {1: DOWN})
    end = t + 6.0
    while t < end - 1e-9:
        for j in [j for j in rig.w.jobs if j.pad == 0.5]:
            rig.w.queued.append(HosResult("fall_pose", "p1", t, rig.w.generation, pose=Pose(True, 10.0, t),
                                          frame_box=DOWN, searched=True))
        rig.w.jobs.clear()
        rig.frame_at(round(t, 3), {})
        t += DT
    assert len(rig.events("fall_detected")) == 1


def test_lost_person_found_upright_by_search_never_recovers():
    """Tracking loss is never a recovery: searches finding an upright pose at the old box do not end the episode."""
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = rig.run(0, 2.0, {1: UP})
    t = rig.run(t, 8.0, {1: DOWN})
    assert len(rig.events("fall_detected")) == 1
    end = t + 6.0
    while t < end - 1e-9:
        for j in [j for j in rig.w.jobs if j.pad == 0.5]:
            rig.w.queued.append(HosResult("fall_pose", "p1", t, rig.w.generation, pose=Pose(False, 90.0, t),
                                          frame_box=UP, searched=True))
        rig.w.jobs.clear()
        rig.frame_at(round(t, 3), {})
        t += DT
    assert rig.events("fall_recovered") == []


def test_role_follows_the_current_frame_position():
    """Final review I10: V8 builds a person's events before Hospital.step; the rules call note_point with the current
    position first, so a person who just left the staff area gets no role on that same frame's events."""
    rig = Rig([staff_binding("geometry", ["z"])], {"z": {"id": "z", "poly": LEFT}})
    rig.run(0, 1.0, {1: (100, 100, 160, 400)})
    assert rig.h.role_fields("p1") == {"role": "unknown"}
    rig.h.note_point("p1", (1530 / W, 400 / H))     # this frame: already in the right half
    assert rig.h.role_fields("p1") == {}
    rig.h.note_point("p1", (130 / W, 400 / H))
    assert rig.h.role_fields("p1") == {"role": "unknown"}


def test_unknown_pose_widens_the_next_crop():
    """Real fall clip (fall-04): a box holding only the legs gives a pose without shoulders/hips (unknown). The next
    pose crops for that person are wide (WIDE_PAD) so the whole body is seen; a known pose goes back to normal."""
    from fall_rules import Pose
    from hospital import WIDE_PAD
    rig = Rig([fall_binding()])
    t = rig.run(0, 1.0, {1: UP})
    rig.w.queued.append(HosResult("fall_pose", "p1", t, rig.w.generation, pose=Pose(None, 90.0, t), frame_box=UP))
    rig.w.jobs.clear()
    t = rig.run(t, t + 1.0, {1: UP})
    pads = [j.pad for j in rig.w.jobs if j.kind == "fall_pose"]
    assert pads and all(p == WIDE_PAD for p in pads)
    rig.w.queued.append(HosResult("fall_pose", "p1", t, rig.w.generation, pose=Pose(False, 85.0, t), frame_box=UP))
    rig.w.jobs.clear()
    rig.run(t, t + 1.0, {1: UP})
    pads = [j.pad for j in rig.w.jobs if j.kind == "fall_pose"]
    assert pads and all(p == 0.10 for p in pads)


# Stall work 2026-12-23: people's pose checks share frames, so the worker reads fewer GPU frames.
OTHER = (900, 100, 940, 300)


def pose_pts(rig, subject, t_from_pts=0):
    return [j.pts for j in rig.w.jobs if j.kind == "fall_pose" and j.subject == subject and j.pts > t_from_pts]


def test_two_people_pose_checks_land_on_the_same_frames():
    rig = Rig([fall_binding()])
    rig.run(0, 0.25, {1: UP})
    rig.run(0.25, 5.0, {1: UP, 2: OTHER})  # person 2 arrives a quarter second out of step
    p1, p2 = pose_pts(rig, "p1", 3), pose_pts(rig, "p2", 3)
    assert p1 and p1 == p2
    assert len(pose_pts(rig, "p1")) <= 11  # never more often than every 0.5 s


def test_a_still_person_joins_only_when_nearly_due():
    rig = Rig([fall_binding()])
    rig.run(0, 12.0, {1: UP})                       # person 1 still for > 10 s: every 2 s
    rig.w.jobs.clear()
    rig.run(12.0, 20.0, lambda t: {1: UP, 2: (900 + 40 * (int(t * 8) % 2), 100, 940 + 40 * (int(t * 8) % 2), 300)})
    still = [j.t for j in rig.w.jobs if j.subject == "p1"]
    gaps = [b - a for a, b in zip(still, still[1:])]
    assert gaps and min(gaps) >= 1.75 - 1e-6


# Pose sweep (bed-fall clip 2026-12-28): the shared detector sees no one (a person lying, close, half behind the bed),
# so a fall camera with nobody tracked asks pose on the full frame; a person found there is followed by fall rules.
FULL = (0, 0, W, H)


def sweep_jobs(rig):
    return [j for j in rig.w.jobs if getattr(j, "sweep", False)]


def drive_sweep(rig, t0, t1, answer, people=None):
    """Runs frames; every pose job of the sweep subject gets answer(t, job) -> (pose, box) or None (nobody found)."""
    t = t0
    while t < t1 - 1e-9:
        for j in list(rig.w.jobs):
            if j.kind == "fall_pose" and not j.subject.startswith("p"):
                got = answer(t, j)
                pose, box = got if got is not None else (None, None)
                rig.w.queued.append(HosResult("fall_pose", j.subject, t, rig.w.generation, pose=pose,
                                              frame_box=box, searched=True, pad=j.pad))
        rig.w.jobs.clear()
        rig.frame_at(round(t, 3), people or {})
        t += DT
    return round(t, 3)


def test_sweep_full_frame_when_no_one_is_tracked():
    rig = Rig([fall_binding()])
    rig.run(0, 2.0, {})
    jobs = sweep_jobs(rig)
    assert 3 <= len(jobs) <= 5
    assert all(j.box == FULL and j.kind == "fall_pose" for j in jobs)
    assert len({j.subject for j in jobs}) == 1 and uuid.UUID(jobs[0].subject)


def test_no_sweep_while_a_person_is_tracked():
    rig = Rig([fall_binding()])
    rig.run(0, 2.0, {1: UP})
    assert sweep_jobs(rig) == []


def test_no_sweep_without_fall_binding():
    rig = Rig([staff_binding()])
    rig.run(0, 2.0, {})
    assert rig.w.jobs == []


def test_sweep_finds_a_fallen_person_and_alerts_once():
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = drive_sweep(rig, 0, 2.0, lambda t, j: (Pose(False, 88.0, t), UP))
    drive_sweep(rig, t, t + 8.0, lambda t, j: (Pose(True, 10.0, t), DOWN))
    (e,) = rig.events("fall_detected")
    assert uuid.UUID(e["presence_id"]) and e["track_id"].startswith("pose-")
    import re
    assert re.fullmatch(r"[A-Za-z0-9._-]+", e["track_id"])


def test_sweep_follows_the_found_person_around_its_box():
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = drive_sweep(rig, 0, 1.0, lambda t, j: (Pose(False, 88.0, t), UP))
    rig.run(t, t + 1.0, {})                                   # no more answers: look at the next requests
    later = [j for j in rig.w.jobs if j.kind == "fall_pose"]
    assert later and all(j.box != FULL and j.pad == 0.5 for j in later)


def test_sweep_losing_a_fallen_person_never_recovers_and_keeps_searching_there():
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = drive_sweep(rig, 0, 2.0, lambda t, j: (Pose(False, 88.0, t), UP))
    t = drive_sweep(rig, t, t + 8.0, lambda t, j: (Pose(True, 10.0, t), DOWN))
    assert len(rig.events("fall_detected")) == 1
    t = drive_sweep(rig, t, t + 15.0, lambda t, j: None)     # not found any more
    rig.run(t, t + 1.0, {})
    assert rig.events("fall_recovered") == []
    later = [j for j in rig.w.jobs if j.kind == "fall_pose"]
    assert later and all(j.box != FULL for j in later)       # still searched where the fall was


def test_sweep_forgets_an_idle_person_not_found_for_10s():
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = drive_sweep(rig, 0, 1.0, lambda t, j: (Pose(False, 88.0, t), UP))
    first = sweep_jobs(rig) or None
    t = drive_sweep(rig, t, t + 11.0, lambda t, j: None)
    rig.run(t, t + 1.0, {})
    jobs = sweep_jobs(rig)
    assert jobs and all(j.box == FULL for j in jobs)           # back to the full frame, a new subject
    assert rig.h.fall.subjects() == []


def test_sweep_person_outside_the_fall_area_is_ignored():
    from fall_rules import Pose
    right = (1500, 260, 1700, 320)
    rig = Rig([fall_binding(scope="geometry", zones=["z"])], zones={"z": {"poly": LEFT}})
    t = drive_sweep(rig, 0, 2.0, lambda t, j: (Pose(False, 88.0, t), (1500, 100, 1540, 300)))
    drive_sweep(rig, t, t + 8.0, lambda t, j: (Pose(True, 10.0, t), right))
    assert rig.events("fall_detected") == []


def test_tracked_and_swept_same_fall_alert_once():
    from fall_rules import Pose
    rig = Rig([fall_binding()])
    t = drive_sweep(rig, 0, 2.0, lambda t, j: (Pose(False, 88.0, t), UP))
    t = drive_sweep(rig, t, t + 8.0, lambda t, j: (Pose(True, 10.0, t), DOWN))
    drive_sweep(rig, t, t + 8.0, lambda t, j: (Pose(True, 10.0, t), DOWN), people={1: DOWN})  # detector now sees her
    assert len(rig.events("fall_detected")) == 1
