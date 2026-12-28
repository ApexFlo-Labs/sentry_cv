"""Fall rules (V9-hos design 5.4-5.6): synthetic tracked boxes at 8 fps, no models."""
from fall_rules import FallTracker, Pose

DT = 0.125
UP = (100, 100, 140, 300)            # w/h 0.2: upright
MID = (100, 180, 190, 300)           # w/h 0.75, h 120: neither upright nor down (slow descent)
DOWN = (60, 260, 260, 320)           # w/h 3.3: down
BED = [(40, 240), (280, 240), (280, 330), (40, 330)]       # contains MID/DOWN/UP bottom-centres
LOW_BED = [(40, 310), (280, 310), (280, 330), (40, 330)]   # contains only DOWN's bottom-centre


def run(tr, subject, t0, t1, box, events, **kw):
    t = t0
    while t < t1 - 1e-9:
        b = box(t) if callable(box) else box
        p = kw.get("pose")
        p = p(t) if callable(p) else p
        events += tr.observe(subject, round(t, 3), b, pose=p, role=kw.get("role"), beds=kw.get("beds", ()))
        t += DT
    return round(t, 3)


def kinds(events):
    return [e.kind for e in events]


def fast_fall(tr, subject="a", beds=(), down=DOWN, up=UP):
    ev = []
    t = run(tr, subject, 0.0, 2.0, up, ev, beds=beds)
    t = run(tr, subject, t, 6.0, down, ev, beds=beds)
    return ev, t


def test_fast_collapse_confirms_after_3s_critical():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev)
    run(tr, "a", t, 10.0, DOWN, ev)
    assert kinds(ev) == ["fall_detected"]
    e = ev[0]
    assert 5.0 - 1e-6 <= e.t <= 5.125 + 1e-6
    assert e.severity == "critical" and e.bed_context == "no_bed" and e.fall_type == "fall"
    assert e.down_started_at == 2.0 and e.episode_id


def test_slow_descent_is_warning():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev)
    t = run(tr, "a", t, 4.0, MID, ev)
    run(tr, "a", t, 15.0, DOWN, ev)
    assert kinds(ev) == ["fall_detected"]
    assert ev[0].severity == "warning"


def test_slow_lie_down_in_bed_is_quiet():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev, beds=[BED])
    t = run(tr, "a", t, 4.0, MID, ev, beds=[BED])
    run(tr, "a", t, 64.0, DOWN, ev, beds=[BED])
    assert ev == []


def test_roll_over_in_bed_is_quiet():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev, beds=[BED])
    t = run(tr, "a", t, 4.0, MID, ev, beds=[BED])
    roll = lambda t: Pose(fallen=int(t * 2) % 2 == 0, torso_deg=30.0, t=t, lower_body=[(150, 315), (170, 318)])
    run(tr, "a", t, 64.0, DOWN, ev, beds=[BED], pose=roll)
    assert ev == []


def test_fast_collapse_in_bed_area_alerts():
    tr = FallTracker()
    ev, _ = fast_fall(tr, beds=[BED])
    assert kinds(ev) == ["fall_detected"]
    assert ev[0].bed_context == "in_bed_area" and ev[0].severity == "critical"


def test_down_outside_bed_after_bed_is_bed_fall():
    tr = FallTracker()
    ev = []
    outside = (300, 400, 500, 460)
    t = run(tr, "a", 0.0, 5.0, UP, ev, beds=[BED])           # standing at the bed (bottom-centre inside)
    run(tr, "a", t, 10.0, outside, ev, beds=[BED])
    assert kinds(ev) == ["fall_detected"]
    e = ev[0]
    assert e.fall_type == "bed_fall" and e.bed_context == "from_bed" and e.severity == "critical"


def test_feet_below_bed_edge_alerts():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev, beds=[LOW_BED])
    t = run(tr, "a", t, 4.0, MID, ev, beds=[LOW_BED])
    lying = lambda t: Pose(fallen=True, torso_deg=20.0, t=t, lower_body=[(150, 340), (170, 340)])
    run(tr, "a", t, 15.0, DOWN, ev, beds=[LOW_BED], pose=lying)
    assert kinds(ev) == ["fall_detected"]
    assert ev[0].bed_context == "beside_bed" and ev[0].fall_type == "fall"


def test_undetermined_pose_never_upright():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    unknown = lambda t: Pose(fallen=None, torso_deg=90.0, t=t, lower_body=[])
    run(tr, "a", t, t + 5.0, DOWN, ev, pose=unknown)
    assert kinds(ev) == ["fall_detected"]


def test_recovery_after_2s_upright():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    t2 = run(tr, "a", t, t + 1.875, UP, ev)
    assert kinds(ev) == ["fall_detected"]
    run(tr, "a", t2, t2 + 1.0, UP, ev)
    assert kinds(ev) == ["fall_detected", "fall_recovered"]
    assert ev[1].episode_id == ev[0].episode_id and ev[1].down_seconds > 0


def test_track_lost_while_down_never_recovers():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    end = t + 200.0
    while t < end:
        tr.missing("a", t)
        tr.tick(t)
        t += DT
    assert kinds(ev) == ["fall_detected"]
    assert tr.open_episode("a") is None


def test_occlusion_gap_does_not_advance_recovery():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    ev += tr.observe("a", t + 5.0, UP)
    ev += tr.observe("a", t + 10.0, UP)
    assert kinds(ev) == ["fall_detected"]


def test_gap_does_not_advance_confirmation():
    tr = FallTracker()
    ev = []
    run(tr, "a", -2.0, 0.0, UP, ev)
    ev += tr.observe("a", 0.0, DOWN)
    ev += tr.observe("a", 4.0, DOWN)
    assert ev == []


def test_reattach_continues_episode():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    for _ in range(80):
        tr.missing("a", t)
        t += DT
    assert tr.reattach("b", t, DOWN) == "a"
    t = run(tr, "b", t, t + 2.0, DOWN, ev)
    assert kinds(ev) == ["fall_detected"]
    run(tr, "b", t, t + 3.0, UP, ev)
    assert kinds(ev) == ["fall_detected", "fall_recovered"]
    assert ev[1].episode_id == ev[0].episode_id


def test_reattach_ambiguous_refuses():
    tr = FallTracker()
    ev, t = fast_fall(tr, "a")
    far = (DOWN[0] + 150, DOWN[1], DOWN[2] + 150, DOWN[3])   # a second fall 150 px away (not the same spot)
    ev2, t = fast_fall(tr, "c", down=far)
    assert kinds(ev2) == ["fall_detected"]
    for _ in range(8):
        tr.missing("a", t)
        tr.missing("c", t)
        t += DT
    mid = (135, 230, 335, 320)                               # centre within one box height of both
    assert tr.reattach("b", t, mid) is None


def test_staff_kneeling_not_fall_until_immobile():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev, role="staff")
    t = run(tr, "a", t, 4.0, MID, ev, role="staff")
    kneel = lambda t: Pose(fallen=False, torso_deg=60.0, t=t, lower_body=[])
    jitter = lambda t: (60 + (10 if int(t * 8) % 2 else 0), 220, 200 + (10 if int(t * 8) % 2 else 0), 320)
    t = run(tr, "a", t, 14.0, jitter, ev, role="staff", pose=kneel)
    assert ev == []
    run(tr, "a", t, 18.0, (60, 220, 200, 320), ev, role="staff", pose=kneel)
    assert kinds(ev) == ["fall_detected"]


def test_cooldown_60s_after_recovery():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    t = run(tr, "a", t, t + 3.0, UP, ev)
    recovered_at = ev[-1].t
    t = run(tr, "a", t, recovered_at + 10.0, UP, ev)
    t = run(tr, "a", t, t + 5.0, DOWN, ev)
    assert kinds(ev) == ["fall_detected", "fall_recovered"]
    t = run(tr, "a", t, t + 3.0, UP, ev)
    t = run(tr, "a", t, recovered_at + 70.0, UP, ev)
    run(tr, "a", t, t + 5.0, DOWN, ev)
    assert kinds(ev).count("fall_detected") == 2


def test_close_is_silent():
    tr = FallTracker()
    ev, t = fast_fall(tr)
    assert tr.close("a") is None
    run(tr, "a", t, t + 5.0, UP, ev)
    assert kinds(ev) == ["fall_detected"]
    assert tr.open_episode("a") is None


def test_reattach_refuses_upright_visitor():
    """Final review C1: a standing visitor near a hidden fallen patient must not inherit the episode."""
    tr = FallTracker()
    ev, t = fast_fall(tr)
    for _ in range(8):
        tr.missing("a", t)
        t += DT
    assert tr.reattach("visitor", t, UP) is None
    run(tr, "visitor", t, t + 5.0, UP, ev)
    assert kinds(ev) == ["fall_detected"]


def test_one_ambiguous_pose_in_bed_is_not_upright():
    """Final review I4: one not-fallen pose with a lying torso in a narrow box is not 'upright' (no fast descent)."""
    tr = FallTracker()
    ev = []
    legs = [(150, 315), (170, 318)]
    t = run(tr, "a", 0.0, 2.0, UP, ev, beds=[BED])
    t = run(tr, "a", t, 4.0, MID, ev, beds=[BED])
    lying = lambda t: Pose(fallen=True, torso_deg=20.0, t=t, lower_body=legs)
    t = run(tr, "a", t, 30.0, DOWN, ev, beds=[BED], pose=lying)
    ev += tr.observe("a", t, MID, pose=Pose(fallen=False, torso_deg=30.0, t=t, lower_body=legs), beds=[BED])
    run(tr, "a", round(t + DT, 3), t + 20.0, DOWN, ev, beds=[BED], pose=lying)
    assert ev == []


def test_second_track_on_the_same_fallen_person_never_alerts_twice():
    """fall-04 clip in the image: the detector lost the man as he fell (searches confirmed the fall) while a new track
    started on his legs at the same spot; that track must not raise a second fall_detected. It takes over the episode
    of the lost track (so a later recovery belongs to the same fall)."""
    tr = FallTracker()
    ev, t = fast_fall(tr, "a")
    legs = (150, 270, 260, 320)                       # part of DOWN, w/h 2.2
    for _ in range(2):
        tr.missing("a", t)
        t += DT
    lying = lambda t: Pose(fallen=True, torso_deg=10.0, t=t)
    t = run(tr, "b", t, t + 6.0, legs, ev, pose=lying)
    assert kinds(ev) == ["fall_detected"]
    assert tr.open_episode("b") == ev[0].episode_id and tr.open_episode("a") is None


def test_two_tracks_seen_on_one_fall_alert_once():
    tr = FallTracker()
    ev = []
    t = run(tr, "a", 0.0, 2.0, UP, ev)
    run(tr, "b", 0.0, 2.0, (110, 110, 150, 310), ev)
    t2 = t
    while t2 < 8.0 - 1e-9:
        ev += tr.observe("a", round(t2, 3), DOWN)
        ev += tr.observe("b", round(t2, 3), (70, 262, 255, 322))
        t2 += DT
    assert kinds(ev) == ["fall_detected"]


# Left the bed, now low on the floor (YouTube bed-fall clip 2026-12-28): crouched beside the bed, torso 66 deg,
# box w/h 0.96 - not lying, so the plain ground rule (w/h >= 1.0) misses it.
IN_BED = [(150, 300), (200, 300)]                     # lower body on the mattress (inside BED)
CROUCH = (300, 400, 396, 500)                         # w/h 0.96, outside BED
OFF_BED = [(330, 480), (360, 490)]


def _bed_then(tr, ev, after, after_pose, beds=(BED,), t_end=12.0, lie_s=4.0):
    lying = lambda t: Pose(fallen=False, torso_deg=45.0, t=t, lower_body=IN_BED)
    sitting = lambda t: Pose(fallen=False, torso_deg=85.0, t=t, lower_body=IN_BED)
    t = run(tr, "a", 0.0, lie_s, DOWN, ev, beds=beds, pose=lying)      # lying in bed: resting, quiet
    t = run(tr, "a", t, lie_s + 1.0, UP, ev, beds=beds, pose=sitting)          # sits up
    return run(tr, "a", t, t_end, after, ev, beds=beds, pose=after_pose)


def crouched(t):
    return Pose(fallen=False, torso_deg=66.0, t=t, lower_body=OFF_BED)


def test_crouched_on_floor_after_leaving_bed_is_bed_fall():
    tr = FallTracker()
    ev = []
    _bed_then(tr, ev, CROUCH, crouched)
    assert kinds(ev) == ["fall_detected"]
    e = ev[0]
    assert e.fall_type == "bed_fall" and e.bed_context == "from_bed" and e.severity == "critical"


def test_crouched_without_bed_history_is_quiet():
    tr = FallTracker()
    ev = []
    standing = lambda t: Pose(fallen=False, torso_deg=88.0, t=t, lower_body=OFF_BED)
    t = run(tr, "a", 0.0, 3.0, (300, 200, 360, 500), ev, beds=[BED], pose=standing)   # visitor beside the bed
    run(tr, "a", t, 12.0, CROUCH, ev, beds=[BED], pose=crouched)                       # kneels down
    assert ev == []


def test_sitting_on_bed_edge_after_bed_is_quiet():
    tr = FallTracker()
    ev = []
    _bed_then(tr, ev, (300, 380, 360, 500), crouched)                  # w/h 0.5: sitting/leaning, not low
    assert ev == []


def test_crouched_long_after_leaving_bed_is_quiet():
    tr = FallTracker()
    ev = []
    standing = lambda t: Pose(fallen=False, torso_deg=88.0, t=t, lower_body=OFF_BED)
    t = _bed_then(tr, ev, (300, 200, 360, 500), standing, t_end=20.0)  # got up and stood 15 s
    run(tr, "a", t, 30.0, CROUCH, ev, beds=[BED], pose=crouched)
    assert ev == []


def test_crouched_after_bed_without_bed_zone_is_quiet():
    tr = FallTracker()
    ev = []
    _bed_then(tr, ev, CROUCH, crouched, beds=(), lie_s=2.0)             # no bed configured: rule B never applies
    # (lying 2 s: under stay_down_s, so only the crouch could alert)
    assert ev == []
