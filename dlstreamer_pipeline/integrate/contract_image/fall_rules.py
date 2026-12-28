"""Fall rules for the hospital build (V9-hos design 5.4-5.6, HOSPITAL_CV.md).

Ported from the sample project (fall_detection/detector.py, its defaults) into the camera event process, keyed by the
V8 presence id. Changes against the sample:
  - gaps: down and upright time grow only between observations at most max_gap_s apart; a frame the subject is missing
    from (missing()) or a longer interval adds nothing, so lost frames never confirm a fall or a recovery;
  - a pose whose shoulders or hips are not visible (fallen None) is no pose: it never makes the person upright;
  - bed zones are context, not silencing: quiet only for a slow lie-down with the lower body inside a bed polygon;
  - episodes: one fall_detected, then one fall_recovered after 2 s upright, only from an observation; a lost subject is
    never recovered; a new track at the same spot that is itself down continues the episode (reattach; never a standing person); 120 s unseen closes it silently.
Standard library only.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FallConfig:
    stay_down_s: float = 3.0
    down_aspect: float = 0.85
    upright_aspect: float = 0.55
    height_collapse_frac: float = 0.50
    recent_upright_s: float = 8.0
    recent_bed_s: float = 12.0
    cooldown_s: float = 60.0
    min_height_px: float = 40.0
    pose_ttl_s: float = 2.0
    ground_torso_deg: float = 75.0
    ground_aspect: float = 1.0
    fast_descent_s: float = 1.0
    lying_torso_deg: float = 45.0
    immobile_s: float = 3.0
    move_frac: float = 0.04
    recover_upright_s: float = 2.0
    reattach_s: float = 120.0
    max_gap_s: float = 1.0


@dataclass
class Pose:
    fallen: bool | None
    torso_deg: float
    t: float
    lower_body: list = field(default_factory=list)


@dataclass
class FallEvent:
    kind: str
    subject: str
    episode_id: str
    t: float
    box: tuple
    fall_type: str
    severity: str
    bed_context: str
    down_started_at: float
    down_seconds: float | None = None


EPS = 1e-9


def _inside(point, polygon) -> bool:
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        xi, yi = current
        xj, yj = previous
        if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi:
            inside = not inside
        previous = current
    return inside


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class FallTracker:
    def __init__(self, config: FallConfig | None = None):
        self.c = config or FallConfig()
        self._s: dict[str, dict[str, Any]] = {}

    def _state(self, subject, t, h):
        return self._s.setdefault(subject, {
            "standing_h": h, "last_t": None, "last_seen": t, "down_since": None, "down_acc": 0.0,
            "up_acc": 0.0, "prev_upright": True, "last_upright": 0.0, "last_in_bed": 0.0, "pose": None,
            "lower": None, "last_move_t": t, "last_pos": None, "episode": None, "last_recovery": None,
            "alerted_since": None, "box": None,
        })

    def observe(self, subject, t, box, pose=None, role=None, beds=()) -> list[FallEvent]:
        c = self.c
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        h, w = y2 - y1, x2 - x1
        if h < c.min_height_px:
            return []
        st = self._state(subject, t, h)
        dt = t - st["last_t"] if st["last_t"] is not None and 0 < t - st["last_t"] <= c.max_gap_s + EPS else 0.0
        st["last_t"] = st["last_seen"] = t
        st["box"] = (x1, y1, x2, y2)
        aspect = w / max(h, 1.0)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        pcx, pcy, ph = st["last_pos"] or (cx, cy, h)
        if (abs(cx - pcx) + abs(cy - pcy) + abs(h - ph)) / max(h, 1.0) > c.move_frac:
            st["last_move_t"] = t
        st["last_pos"] = (cx, cy, h)

        if pose is not None and pose.lower_body:
            st["lower"] = (list(pose.lower_body), pose.t)
        if pose is not None and pose.fallen is not None:
            st["pose"] = pose
        p = st["pose"]
        pose_recent = p is not None and t - p.t <= c.pose_ttl_s
        lower = st["lower"]
        points = lower[0] if lower is not None and t - lower[1] <= c.pose_ttl_s else [(cx, y2)]
        mean = (sum(q[0] for q in points) / len(points), sum(q[1] for q in points) / len(points))
        inside = any(_inside(mean, bed) for bed in beds)
        below = any(q[1] > max(b[1] for b in bed) and min(b[0] for b in bed) <= q[0] <= max(b[0] for b in bed)
                    for bed in beds if len(bed) >= 3 for q in points)
        on_ground = pose_recent and p.torso_deg < c.ground_torso_deg and aspect >= c.ground_aspect
        # left the bed, now low beside it (bed-fall clip 2026-12-28: crouched, torso 66 deg, w/h 0.96): only for
        # someone seen in a bed within recent_bed_s, never a visitor kneeling; w/h >= down_aspect, not sitting
        off_bed_low = (pose_recent and bool(beds) and not inside and st["last_in_bed"] > 0
                       and t - st["last_in_bed"] <= c.recent_bed_s
                       and p.torso_deg < c.ground_torso_deg and aspect >= c.down_aspect)
        on_ground = on_ground or off_bed_low
        if pose_recent:
            down = bool(p.fallen) or on_ground
            upright = not down and p.torso_deg >= c.ground_torso_deg  # positive evidence only (lying torso: neither)
        else:
            upright = aspect <= c.upright_aspect
            down = aspect >= c.down_aspect or h <= c.height_collapse_frac * st["standing_h"]
        if upright:
            st["standing_h"] = max(h, st["standing_h"] * 0.995)
            st["last_upright"] = t
            st["up_acc"] = st["up_acc"] + dt if st["prev_upright"] else 0.0
        else:
            st["up_acc"] = 0.0
        st["prev_upright"] = upright
        if down:
            if st["down_since"] is None:
                st["down_since"], st["down_acc"] = t, 0.0
            else:
                st["down_acc"] += dt
        else:
            st["down_since"], st["down_acc"], st["alerted_since"] = None, 0.0, None

        if inside and not below:
            st["last_in_bed"] = t

        episode = st["episode"]
        if episode is not None:
            if upright and st["up_acc"] >= c.recover_upright_s - EPS:
                st["episode"] = None
                st["last_recovery"] = t
                started = t - st["up_acc"]
                return [FallEvent("fall_recovered", subject, episode["id"], t, st["box"], episode["fall_type"],
                                  episode["severity"], episode["bed_context"], episode["down_started_at"],
                                  round(max(0.0, started - episode["down_started_at"]), 3))]
            return []
        if not down or st["down_acc"] < c.stay_down_s - EPS or st["alerted_since"] == st["down_since"]:
            return []
        if st["last_recovery"] is not None and t - st["last_recovery"] < c.cooldown_s:
            return []
        pose_down = pose_recent and (bool(p.fallen) or on_ground)
        if not (pose_down or t - st["last_upright"] <= c.recent_upright_s):
            return []
        since = st["down_since"] - st["last_upright"]
        descent = since if st["last_upright"] > 0 and 0 <= since <= c.recent_upright_s else None
        fast = descent is not None and descent <= c.fast_descent_s
        controlled = descent is not None and descent > c.fast_descent_s
        lying_flat = pose_recent and p.torso_deg < c.lying_torso_deg
        intentional = (str(role or "").lower() == "staff" and not fast and not lying_flat) or (controlled and not lying_flat)
        if t - st["last_move_t"] >= c.immobile_s:
            intentional = False
        if intentional:
            return []
        fall_type = "fall"
        if not beds:
            context = "no_bed"
        elif below:
            context = "beside_bed"
        elif inside:
            if not fast:
                return []  # slow lie-down with the lower body in the bed: resting, not a fall
            context = "in_bed_area"
        elif st["last_in_bed"] > 0 and t - st["last_in_bed"] <= c.recent_bed_s:
            context, fall_type = "from_bed", "bed_fall"
        else:
            context = "beside_bed"
        severity = "critical" if fast or fall_type == "bed_fall" else "warning"
        st["alerted_since"] = st["down_since"]
        near = self._open_near(subject, t)
        if near is not None:  # one fall, two tracks (fall-04 clip): never a second fall_detected for the same spot
            other = self._s[near]
            if other["last_seen"] < t:  # that track is lost: this one continues its episode (no new event)
                st["episode"], st["up_acc"], st["prev_upright"] = other["episode"], 0.0, False
                del self._s[near]
            return []
        st["episode"] = {"id": str(uuid.uuid4()), "fall_type": fall_type, "severity": severity,
                         "bed_context": context, "down_started_at": st["down_since"]}
        return [FallEvent("fall_detected", subject, st["episode"]["id"], t, st["box"], fall_type, severity, context,
                          st["down_since"])]

    def missing(self, subject, t) -> None:
        st = self._s.get(subject)
        if st is not None:
            st["last_t"] = None  # the next observation is not contiguous: nothing accumulates across the gap

    def reattach(self, subject, t, box) -> str | None:
        if subject in self._s:
            return None
        if (float(box[2]) - float(box[0])) / max(1.0, float(box[3]) - float(box[1])) < self.c.down_aspect:
            return None  # only a new track that is itself down continues an episode (a standing visitor never does)
        h = max(1.0, float(box[3]) - float(box[1]))
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        found = []
        for old, st in self._s.items():
            if st["episode"] is None or st["box"] is None or t - st["last_seen"] > self.c.reattach_s:
                continue
            b = st["box"]
            ocx, ocy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            if _iou(box, b) >= 0.5 or ((cx - ocx) ** 2 + (cy - ocy) ** 2) ** 0.5 <= h:
                found.append(old)
        if len(found) != 1:
            return None
        st = self._s.pop(found[0])
        st["last_t"], st["prev_upright"], st["up_acc"] = None, False, 0.0  # recovery restarts from zero after the gap
        self._s[subject] = st
        return found[0]

    def _open_near(self, subject, t) -> str | None:
        """Another subject with an open episode at this subject's spot (IoU >= 0.3 or centre within one box height),
        seen within reattach_s."""
        box = self._s[subject]["box"]
        h = max(1.0, box[3] - box[1])
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        for other, st in self._s.items():
            if other == subject or st["episode"] is None or st["box"] is None or t - st["last_seen"] > self.c.reattach_s:
                continue
            b = st["box"]
            if _iou(box, b) >= 0.3 or (((b[0] + b[2]) / 2.0 - cx) ** 2 + ((b[1] + b[3]) / 2.0 - cy) ** 2) ** 0.5 <= h:
                return other
        return None

    def close(self, subject) -> None:
        self._s.pop(subject, None)

    def close_all(self) -> None:
        self._s.clear()

    def is_candidate(self, subject) -> bool:
        st = self._s.get(subject)
        return st is not None and (st["episode"] is not None or not st["prev_upright"])

    def open_episode(self, subject) -> str | None:
        st = self._s.get(subject)
        return st["episode"]["id"] if st is not None and st["episode"] is not None else None

    def last_box(self, subject):
        st = self._s.get(subject)
        return st["box"] if st is not None else None

    def subjects(self):
        return list(self._s)

    def tick(self, t) -> None:
        for subject in [s for s, st in self._s.items() if t - st["last_seen"] > self.c.reattach_s]:
            del self._s[subject]  # unseen too long: episode closed internally, nothing sent
