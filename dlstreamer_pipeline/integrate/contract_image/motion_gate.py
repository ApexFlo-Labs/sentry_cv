"""Motion gate as T2 (sentry_cv v8-t2-fix2f; user decision 2026-11-24), for her engine's per-camera branch.

T2's design, same element and same numbers; the per-frame work is in C (cmotion.c, appended to the copy of her
cgates.c), like her other per-frame steps - a Python probe per frame froze the whole engine in a test (2026-11-24):
  gvamotiondetect (VA surface, luma) gives the per-frame motion vote ("motion" regions);
  T2's SurfaceSwitch: quiet -> active when motion is seen in 4 of the last 14 frames (or a detection on a check frame);
  active -> quiet after 6 admitted frames in a row with no detector box and no recent fire/smoke box;
  while quiet, one frame every 5 s still goes to the models (safety sweep);
  quiet frames are dropped BEFORE the shared detector (no inference, tracking, faces, plates or pixels).
The camera's event process learns its quiet-frame count from its shared-memory header (QUIET_SLOT, published once a
second by the engine's watchdog) and runs V8EventPipeline.process_quiet for each (as T2's DlsMotionPolicyGate does).
The fire/smoke branch is split off before the gate and is never gated (as T2). As in T2 the "motion" regions stay on the
frame; the rules ignore that label, the detector and the plate/face steps only use their own classes.
MOTION_GATE=0 turns it off (every frame to the detector, as before).
"""
import ctypes
import os

import usecase_gates

ENABLED = os.getenv("MOTION_GATE", "1") != "0"
QUIET_SLOT = 100  # int64 slot (16..79 are her frame-request slots) in each camera's shared-memory header: quiet frames so far (engine -> event process)
# Motion detection only while the camera is quiet (2026-11-25): gvamotiondetect on a side branch; its C probe drops
# frames before it while the camera is active. Same element settings as before.
ELEMENT = ("tee name=mt{n} ! queue name=mq{n} leaky=downstream max-size-buffers=2 ! "
           "gvamotiondetect name=mot{n} pixel-diff-threshold=15 motion-threshold=0.05 block-size=64 confirm-frames=1 "
           "min-persistence=1 max-miss=0 min-rel-area=0.0005 ! fakesink name=mfs{n} sync=false async=false "
           "mt{n}. ! identity name=mg{n} silent=true ! ")
_STATS = ("tracking", "passed", "quiet", "motion", "sweeps", "fire_hits", "det_hits", "motion_runs")


def element(n):
    return ELEMENT.format(n=n) if ENABLED else ""


def _pad(pipeline, name, direction):
    return ctypes.c_void_p(hash(pipeline.get_by_name(name).get_static_pad(direction)))


def attach(pipeline, cam, cg):
    """C probes for camera cam (its branch elements mg<n>, vd<n>, fdet<n>); a reused idle branch keeps its probes and
    is reset for the new camera. Returns the gate handle (None when disabled)."""
    if not ENABLED:
        return None
    cg.cmotion_new.restype = ctypes.c_void_p
    cg.cmotion_attach.argtypes = [ctypes.c_void_p] * 6
    cg.cmotion_reset.argtypes = [ctypes.c_void_p]
    cg.cmotion_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cg.cmotion_set_fire.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gate = cam.get("motion")
    if gate is None:
        n = cam["n"]
        gate = cam["motion"] = ctypes.c_void_p(cg.cmotion_new())
        cam["motion_cg"] = cg
        cg.cmotion_attach(gate, _pad(pipeline, f"mg{n}", "sink"), _pad(pipeline, f"vd{n}", "src"),
                          _pad(pipeline, f"fdet{n}", "src"), _pad(pipeline, f"mot{n}", "sink"), _pad(pipeline, f"mot{n}", "src"))
    else:
        cg.cmotion_reset(gate)
    if usecase_gates.ENABLED:  # review fix F1: fire use case off -> the gate does not wait for fire results
        cg.cmotion_set_fire(gate, usecase_gates.fire_flag(cam))
    cam["motion_quiet_base"] = stats(cam)["quiet"]
    return gate


def stats(cam):
    out = (ctypes.c_long * len(_STATS))()
    cam["motion_cg"].cmotion_stats(cam["motion"], out)
    return dict(zip(_STATS, out))


def publish(cams):
    """Once a second (engine watchdog): each camera's quiet-frame count into its shared-memory header. Counted from
    when the camera got the branch, so a reused branch starts at 0 for the new camera."""
    for c in cams:
        if c.get("motion") is not None and c.get("hdr") is not None:
            c["hdr"][QUIET_SLOT] = stats(c)["quiet"] - c.get("motion_quiet_base", 0)


def summary(cams):
    """One line for the engine report: per camera active/quiet, frames passed/quiet, motion votes, sweeps, hits."""
    parts = []
    for c in cams:
        if c.get("motion") is None:
            continue
        s = stats(c)
        parts.append(f"{c['name']}={'active' if s['tracking'] else 'quiet'} pass={s['passed']} quiet={s['quiet']} "
                     f"motion={s['motion']} motion_runs={s['motion_runs']} sweeps={s['sweeps']} det_hits={s['det_hits']} fire_hits={s['fire_hits']}")
    return "; ".join(parts)


def quiet_total(cams):
    return sum(stats(c)["quiet"] for c in cams if c.get("motion") is not None)


HOLD_SLOT = 110  # V9-hos: int64 slot of the camera's shared header (event_worker_shm H[110]) - hold-until, monotonic ns


def set_hold(cam, slot=HOLD_SLOT):
    """V9-hos (design 8.1): the camera's event process keeps the gate active while a fall is watched (hospital.py
    writes H[110] = CLOCK_MONOTONIC ns until which to stay active; cmotion.c reads it before dropping frames).
    Called once the camera's shared header exists (it is created after the gate is attached)."""
    if not ENABLED or cam.get("motion") is None or cam.get("hdr") is None:
        return
    cg = cam["motion_cg"]
    cg.cmotion_set_hold.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cg.cmotion_set_hold(cam["motion"], ctypes.c_void_p(cam["hdr"].ctypes.data + slot * 8))
