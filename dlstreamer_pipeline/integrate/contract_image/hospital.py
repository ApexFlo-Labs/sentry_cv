"""V9-hos fall detection and staff classification on the camera's rules thread (design 5.3-5.8, 8; HOSPITAL_CV.md).

Runs once per evaluated frame, after V8's own per-person rules (v8_events._process_frame), on the tracked people:
  - fall_detection binding: people inside its watch area (zones, or the whole frame) go through FallTracker; pose is
    requested about twice a second per person, every frame while a fall candidate, every 2 s after 10 s upright and
    still; a fall candidate whose track disappears is searched around its last box (the detector may miss a lying
    person); events fall_detected / fall_recovered with the full frame as evidence; the motion gate is held awake
    while anyone is watched or a candidate/episode is open;
  - staff_classification binding: people inside its area get staff crops (StaffVote); their person events carry role.
Model requests go to the camera's HosWorker and never block this thread. reconfigure() on every revision: a changed
fall binding closes open episodes silently and invalidates pending requests (generation); staff roles survive unless
the staff binding changed.
"""
from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone

from fall_rules import FallConfig, FallTracker
from hos_worker import HosJob
from staff_vote import StaffVote

POSE_EVERY_S = 0.5        # watched person, moving or recently moved
POSE_STILL_EVERY_S = 2.0  # upright and still for more than STILL_AFTER_S
STILL_AFTER_S = 10.0
SEARCH_EVERY_S = 0.5      # lost candidate / open episode: pose around the last box
SEARCH_FOR_S = 10.0
WIDE_PAD = 2.0            # pose crop pad after an unknown pose (box holds only part of the body, e.g. legs)
WIDE_FOR_S = 10.0
DEBUG = os.getenv("HOS_DEBUG") == "1"         # wide crops for this long after the last unknown pose (known pose from a normal crop: off)
STAFF_JOB_GAP_S = 1.0
JOIN_EARLY_S = 0.25       # a pose check this close to due joins a frame that is read anyway (at most half its interval)
STAFF_FORGET_S = 300.0
SWEEP_EVERY_S = 0.5       # fall camera with nobody tracked: pose on the full frame (bed-fall clip 2026-12-28)
SWEEP_FORGET_S = 10.0     # a swept person not found again for this long, and not down: forgotten


def utc(value: float) -> str:  # as v8_events.utc
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace("+00:00", "Z")


def bbox_normalized(box, width, height):  # as v8_events.bbox_normalized
    x1, y1, x2, y2 = box
    return {"x1": max(0.0, min(1.0, float(x1) / width)), "y1": max(0.0, min(1.0, float(y1) / height)),
            "x2": max(0.0, min(1.0, float(x2) / width)), "y2": max(0.0, min(1.0, float(y2) / height))}


def _inside(point, poly) -> bool:
    x, y = point
    result = False
    previous = poly[-1]
    for current in poly:
        ax, ay = current
        bx, by = previous
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / ((by - ay) or 1e-9) + ax:
            result = not result
        previous = current
    return result


class Hospital:
    def __init__(self, pipeline, worker, frame_fn, hold_fn, config: FallConfig | None = None, clock=time.monotonic):
        self.p, self.w, self.frame_fn, self.hold_fn, self.clock = pipeline, worker, frame_fn, hold_fn, clock
        self.fall = FallTracker(config)
        self.staff = StaffVote()
        self.generation = 0
        self.fall_bindings, self.staff_bindings, self.zones = [], [], {}
        self._fall_sig = self._staff_sig = None
        self.counters = {"recovery_dropped": 0}
        self._reading, self._pose_plan = False, []  # per step: frame read for a crop / pose checks of this frame
        self._reset_fall()
        self.in_staff, self.staff_job_at, self.staff_seen = {}, {}, {}
        self.reconfigure(pipeline.bindings, pipeline.zones)

    @property
    def active(self) -> bool:
        return bool(self.fall_bindings or self.staff_bindings)

    def _reset_fall(self):
        self.fall.close_all()
        self.poses, self.pose_job_at, self.still, self.cand_frame, self.lost = {}, {}, {}, {}, {}
        self.wide_until = {}
        self._debug_at = -1e18
        self.subject_info, self.accepted = {}, set()
        self._new_sweep()

    def _new_sweep(self):
        """Pose sweep subject: its own presence id (uuid) and track id; the detector never tracked this person."""
        self.sweep_subject, self.sweep_at, self.sweep_seen = str(uuid.uuid4()), -1e18, None

    def _signature(self, bindings, zones):
        sig = []
        for b in bindings:
            ids = list(b.get("geometry_ids") or []) + list(b.get("bed_geometry_ids") or [])
            polys = tuple(tuple(tuple(p) for p in (zones.get(g) or {}).get("poly") or ()) for g in ids)
            sig.append((b.get("use_case_id"), b.get("scope"), tuple(b.get("geometry_ids") or ()),
                        tuple(b.get("bed_geometry_ids") or ()), polys))
        return tuple(sig)

    def reconfigure(self, bindings, zones) -> None:
        zones = zones or {}
        fall = [b for b in bindings or [] if b.get("app") == "fall_detection"]
        staff = [b for b in bindings or [] if b.get("app") == "staff_classification"]
        fall_sig, staff_sig = self._signature(fall, zones), self._signature(staff, zones)
        changed = False
        if fall_sig != self._fall_sig:
            self._reset_fall()  # open episodes closed internally, no fall_recovered (design 5.6, 8.5)
            changed = True
        if staff_sig != self._staff_sig:
            self.staff.clear()
            self.in_staff, self.staff_job_at, self.staff_seen = {}, {}, {}
            changed = True
        self.fall_bindings, self.staff_bindings, self.zones = fall, staff, zones
        self._fall_sig, self._staff_sig = fall_sig, staff_sig
        if changed:
            self.generation += 1
            self.w.set_generation(self.generation)

    def _contains(self, binding, point) -> bool:
        ids = binding.get("geometry_ids") or []
        if binding.get("scope") == "full_frame" or not ids:
            return True
        return any(_inside(point, self.zones[g]["poly"]) for g in ids if g in self.zones)

    def _zone_id(self, binding, point):
        if binding.get("scope") == "full_frame":
            return None
        return next((g for g in binding.get("geometry_ids") or [] if g in self.zones
                     and _inside(point, self.zones[g]["poly"])), None)

    def _beds(self, binding, width, height):
        return [[(float(x) * width, float(y) * height) for x, y in self.zones[g]["poly"]]
                for g in binding.get("bed_geometry_ids") or [] if g in self.zones]

    def role_fields(self, presence_id) -> dict:
        if not self.staff_bindings or presence_id is None or not self.in_staff.get(presence_id):
            return {}
        role, confidence = self.staff.role(presence_id)
        return {"role": role} if confidence is None else {"role": role, "role_confidence": round(float(confidence), 4)}

    def note_point(self, presence_id, point) -> None:
        """Final review I10: V8's rules call this with the person's current (normalized) bottom-centre before they
        build that person's events, so role_fields reflects this frame's staff-area membership, not the last one."""
        if self.active and self.staff_bindings and presence_id is not None:
            self.in_staff[presence_id] = any(self._contains(b, point) for b in self.staff_bindings)

    def _job(self, kind, subject, pts, now, box, width, height, pad=0.10):
        self._reading = True  # this frame is read for a crop: nearly due pose checks join it (_flush_poses)
        self.w.submit(HosJob(kind=kind, subject=subject, pts=pts, t=now, box=tuple(box), generation=self.generation,
                             frame_size=(width, height), pad=pad))

    def step(self, packet, detections, now, frame_id) -> None:
        if not self.active:
            return
        height, width = packet.frame.shape[:2]
        pts = (getattr(packet, "analytics_state", None) or {}).get("pts")
        self._reading, self._pose_plan = False, []
        for r in self.w.results():
            if r.generation != self.generation:
                continue
            if r.kind == "staff":
                self.staff.add(r.subject, r.t, r.staff_prob)
            else:
                self.poses[r.subject] = r
                if r.pose is None or r.pose.fallen is None:  # no torso in the crop: widen the next crops
                    self.wide_until[r.subject] = now + WIDE_FOR_S
                elif r.pad < WIDE_PAD:  # a known pose from a normal crop: normal crops again
                    self.wide_until.pop(r.subject, None)
        watched = False
        seen = set()
        for d in detections:
            track_id = str(d.metadata["track_id"])
            state = self.p.tracks.get(("person", track_id))
            if state is None:
                continue
            subject = state["id"]
            box = tuple(float(v) for v in d.bbox[:4])
            point = ((box[0] + box[2]) / (2 * width), box[3] / height)
            staff_binding = next((b for b in self.staff_bindings if self._contains(b, point)), None)
            self.in_staff[subject] = staff_binding is not None
            if staff_binding is not None:
                self.staff_seen[subject] = now
                if (pts is not None and now - self.staff_job_at.get(subject, -1e18) >= STAFF_JOB_GAP_S
                        and self.staff.want_crop(subject, now, box[3] - box[1])):
                    self.staff_job_at[subject] = now
                    self._job("staff", subject, pts, now, box, width, height)
            binding = next((b for b in self.fall_bindings if self._contains(b, point)), None)
            if binding is None:
                continue
            watched = True
            seen.add(subject)
            if subject not in self.fall.subjects():
                old = self.fall.reattach(subject, now, box)
                if old is not None and old == self.sweep_subject:
                    self._new_sweep()  # the detector now tracks the swept person: its episode moved to the track
                if old is not None:
                    for table in (self.cand_frame, self.lost, self.poses, self.pose_job_at, self.still):
                        if old in table:
                            table[subject] = table.pop(old)
            self.subject_info[subject] = (track_id, binding)
            r = self.poses.pop(subject, None)
            role = self.staff.role(subject)[0] if self.in_staff.get(subject) else None
            events = self.fall.observe(subject, now, box, r.pose if r is not None else None, role,
                                       self._beds(binding, width, height))
            candidate = self.fall.is_candidate(subject)
            if candidate and subject not in self.cand_frame:
                frame = self.frame_fn()
                if frame is not None and getattr(frame, "size", 0):
                    # evidence if the confirmation frame is gone (8.3), with its OWN frame id and capture time
                    self.cand_frame[subject] = (frame.copy(), frame_id, now)
            elif not candidate:
                self.cand_frame.pop(subject, None)
            self.lost.pop(subject, None)
            self._emit(events, now, frame_id, width, height)
            self._schedule_pose(subject, box, now, candidate, pts, width, height)
        if self.fall_bindings:
            watched = self._sweep(now, pts, width, height, frame_id, watched, seen) or watched
        for subject in self.fall.subjects():
            if subject in seen:
                continue
            if not (self.fall.is_candidate(subject) or self.fall.open_episode(subject)):
                self.fall.missing(subject, now)
                continue
            watched = True
            lost = self.lost.setdefault(subject, {"since": now, "search": -1e18})
            r = self.poses.pop(subject, None)
            info = self.subject_info.get(subject)
            searching = pts is not None and now - lost["since"] <= SEARCH_FOR_S and self.fall.last_box(subject) is not None
            if r is not None and r.pose is not None and r.frame_box is not None and info is not None:
                lying = bool(r.pose.fallen) or r.pose.torso_deg < self.fall.c.ground_torso_deg
                if not lying:  # final review I5: a search adds down time only; an upright pose there is no recovery
                    self.fall.missing(subject, now)
                events = self.fall.observe(subject, now, r.frame_box, r.pose, None,
                                           self._beds(info[1], width, height))  # found lying where the box was lost
                self._emit(events, now, frame_id, width, height)
            elif r is not None or not searching:
                self.fall.missing(subject, now)  # a search that found no one, or no search: the gap breaks continuity
            # between searches nothing is called: observe() itself counts no gap longer than max_gap_s (1 s)
            if r is None and searching and now - lost["search"] >= SEARCH_EVERY_S - 1e-9:
                lost["search"] = now
                self._job("fall_pose", subject, pts, now, self.fall.last_box(subject), width, height,
                          pad=WIDE_PAD if self.wide_until.get(subject, -1e18) > now else 0.5)
        self._flush_poses(now, pts, width, height)
        if watched:
            self.hold_fn(self.clock() + 1.0)
        if DEBUG and now - self._debug_at >= 1.0:  # HOS_DEBUG=1 (diagnosis only): per-person fall state once a second
            self._debug_at = now
            for subject, st in list(self.fall._s.items()):
                pose = st.get("pose")
                print(f"hos debug {now:.1f} {subject[:8]} box {[int(v) for v in (st['box'] or ())]} "
                      f"seen {subject in seen} pose {None if pose is None else (pose.fallen, round(pose.torso_deg))} "
                      f"down_acc {st['down_acc']:.1f} episode {st['episode'] is not None} "
                      f"wide {self.wide_until.get(subject, 0) > now} candidate {self.fall.is_candidate(subject)}", flush=True)
        self.fall.tick(now)
        alive = set(self.fall.subjects())
        for table in (self.poses, self.pose_job_at, self.still, self.cand_frame, self.lost, self.subject_info,
                      self.wide_until):
            for subject in [s for s in table if s not in alive]:
                del table[subject]
        for subject in [s for s, t in self.staff_seen.items() if now - t > STAFF_FORGET_S]:
            self.staff.drop(subject)
            for table in (self.staff_seen, self.in_staff, self.staff_job_at):
                table.pop(subject, None)

    def _sweep(self, now, pts, width, height, frame_id, tracked, seen) -> bool:
        """The shared detector may see no one (a person lying, close to the camera, half behind a bed): with nobody
        tracked in a fall area, pose looks at the full frame; the person found is followed with crops around their box
        (pad 0.5, like the lost search). A swept person who is down is searched there even when others are tracked;
        not finding them is never a recovery. Returns True while the swept person is watched (motion gate held)."""
        s = self.sweep_subject
        seen.add(s)  # never handled by the lost-person loop
        r = self.poses.pop(s, None)
        if r is not None and r.pose is not None and r.frame_box is not None:
            box = r.frame_box
            point = ((box[0] + box[2]) / (2 * width), box[3] / height)
            binding = next((b for b in self.fall_bindings if self._contains(b, point)), None)
            if binding is not None:
                self.subject_info[s] = (f"pose-{s[:8]}", binding)
                self.sweep_seen = now
                events = self.fall.observe(s, now, box, r.pose, None, self._beds(binding, width, height))
                if self.fall.is_candidate(s) and s not in self.cand_frame:
                    frame = self.frame_fn()
                    if frame is not None and getattr(frame, "size", 0):
                        self.cand_frame[s] = (frame.copy(), frame_id, now)
                self._emit(events, now, frame_id, width, height)
            else:
                self.fall.missing(s, now)
        elif r is not None:
            self.fall.missing(s, now)  # nobody found: the gap breaks continuity, never a recovery
        down = self.fall.is_candidate(s) or self.fall.open_episode(s) is not None
        known = self.fall.last_box(s) is not None
        if known and not down and (self.sweep_seen is None or now - self.sweep_seen >= SWEEP_FORGET_S - 1e-9):
            self.fall.close(s)
            self.cand_frame.pop(s, None)
            self._new_sweep()
            s, known = self.sweep_subject, False
            seen.add(s)
        if pts is None or (tracked and not down) or now - self.sweep_at < SWEEP_EVERY_S - 1e-9:
            return down or (known and not tracked)
        self.sweep_at = now
        if known:
            self._job("fall_pose", s, pts, now, self.fall.last_box(s), width, height, pad=0.5)
        else:
            self._reading = True
            self.w.submit(HosJob(kind="fall_pose", subject=s, pts=pts, t=now, box=(0, 0, width, height),
                                 generation=self.generation, frame_size=(width, height), pad=0.0, sweep=True))
        return down or known

    def _schedule_pose(self, subject, box, now, candidate, pts, width, height):
        h = max(1.0, box[3] - box[1])
        previous = self.still.get(subject)
        if previous is None:
            still_since = now
        else:
            pb, still_since = previous
            moved = (abs((box[0] + box[2]) - (pb[0] + pb[2])) / 2 + abs((box[1] + box[3]) - (pb[1] + pb[3])) / 2
                     + abs(h - (pb[3] - pb[1]))) / h > 0.04
            if moved:
                still_since = now
        self.still[subject] = (box, still_since)
        last = self.pose_job_at.get(subject, -1e18)
        every = POSE_STILL_EVERY_S if now - still_since >= STILL_AFTER_S else POSE_EVERY_S
        due = candidate or now - last >= every - 1e-9
        near = now - last >= every - min(JOIN_EARLY_S, every / 2) - 1e-9
        if (due or near) and pts is not None:
            self._pose_plan.append((subject, box, due))

    def _flush_poses(self, now, pts, width, height):
        """Pose checks of this frame: the due ones, plus the nearly due ones whenever the frame is read anyway, so
        people's checks share frames and the worker reads fewer GPU frames (stall work 2026-12-23)."""
        if not (self._reading or any(due for _, _, due in self._pose_plan)):
            return
        for subject, box, _ in self._pose_plan:
            self.pose_job_at[subject] = now
            self._job("fall_pose", subject, pts, now, box, width, height,
                      pad=WIDE_PAD if self.wide_until.get(subject, -1e18) > now else 0.10)

    def _evidence(self, event, frame_id, now, subject):
        """The full frame of this observation; if the engine no longer holds it (lazy pixels mark it _pixels_gone),
        the frame copied when the person became a candidate; else an explicit "unavailable" (design 8.3)."""
        for frame, fid, taken in ((self.frame_fn(), frame_id, now), self.cand_frame.get(subject, (None, None, None))):
            if frame is None or not getattr(frame, "size", 0):
                continue
            evidence = self.p._evidence(event, fid, frame, "frame", None, frame.shape, taken)
            if evidence[0].get("_pixels_gone"):
                continue
            event["evidence_ids"] = [evidence[0]["evidence_id"]]
            event["evidence_status"] = "attached"
            return [evidence]
        event["evidence_status"] = "unavailable"
        return []

    def _emit(self, events, now, frame_id, width, height):
        for e in events:
            track_id, binding = self.subject_info.get(e.subject, (None, None))
            if binding is None:
                continue
            point = ((e.box[0] + e.box[2]) / (2 * width), e.box[3] / height)
            if e.kind == "fall_detected":
                event = self.p._event("fall_detected", now, frame_id, binding["use_case_id"],
                                      fall_episode_id=e.episode_id, presence_id=e.subject, track_id=track_id,
                                      zone_id=self._zone_id(binding, point), fall_type=e.fall_type,
                                      severity=e.severity, bed_context=e.bed_context,
                                      down_started_at=utc(e.down_started_at),
                                      bbox_normalized=bbox_normalized(e.box, width, height))
                if self.p._persist(event, self._evidence(event, frame_id, now, e.subject)):
                    self.accepted.add(e.episode_id)
            elif e.kind == "fall_recovered":
                if e.episode_id not in self.accepted:  # never a recovery for a detection delivery did not accept
                    self.counters["recovery_dropped"] += 1
                    continue
                self.accepted.discard(e.episode_id)
                event = self.p._event("fall_recovered", now, frame_id, binding["use_case_id"],
                                      fall_episode_id=e.episode_id, presence_id=e.subject, track_id=track_id,
                                      down_seconds=e.down_seconds)
                self.p._persist(event, self._evidence(event, frame_id, now, e.subject))
