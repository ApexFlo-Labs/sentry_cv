"""Use-case gates (user decision 2026-12-01): a camera's optional engine steps run only when its use cases need them.

Her engine builds the same branch for every camera, so before this every camera ran fire/smoke, plates + OCR and the
face path whatever its desired state asked for; only the events were filtered. Each step now has a per-camera switch,
set at start and flipped LIVE when a new desired-state revision changes the camera's use cases (no rebuild, no restart):
  fire   fire_smoke use case        -> drop probe at the head of the camera's fire branch (before the GPU scaling)
  plates anpr use case              -> our C plate/OCR step skips the camera (cplate.c enabled flag)
  faces  person_identity with the   -> the camera's SCRFD element gets inference-interval = never (DL Streamer reads
         face profile (adaface)        it on every frame); head pose and AdaFace then have no faces to work on
  scene  full-frame scene_search    -> drop probe at the head of the scene tap (scene_windows.py)
  fall   fall_detection use case    -> V9-hos: pose requests for the camera's watched people (hospital.py)
  staff  staff_classification       -> V9-hos: staff crops for the camera's people (hospital.py)
Not gated: decode, the vehicle/person detector and the tracker (nearly every use case needs them).
Consequence (stated to the user): FACE_RECONNECT only helps on cameras with the face use case.
USECASE_GATES=0 turns the switches off (everything runs, as before). Tests run all use cases, so nothing changes there.
"""
import ctypes
import os

from face_profile import FACE_PROFILES

ENABLED = os.getenv("USECASE_GATES", "1") != "0"
STEPS = ("fire", "plates", "faces", "scene", "fall", "staff")  # V9-hos: fall, staff appended (C reads the first four)
NEVER = 4294967295  # gvadetect inference-interval: uint max = skip every frame


def needs(bindings):
    apps = {b.get("app") for b in bindings or []}
    face = any(
        b.get("app") == "person_identity"
        and any(profile in FACE_PROFILES for profile in (b.get("embedding_profile_ids") or []))
        for b in bindings or []
    )
    return {"fire": False,  # V9-hos: fire/smoke removed (hospital_fire_off_patch.py): the fire branch never gets a frame
            "plates": "anpr" in apps,
            "faces": face,
            "scene": any(b.get("app") == "scene_windows" for b in bindings or []),
            "fall": "fall_detection" in apps,
            "staff": "staff_classification" in apps}


def _bindings(cam):
    try:
        return cam["config"]["analytics"]["v8_events"]["v8"]["bindings"]
    except (KeyError, TypeError):
        return []


def flags(cam):
    """The camera's switch ints (owned here, read by the C probes); all on until apply() sets them."""
    if "ugates" not in cam:
        cam["ugates"] = (ctypes.c_int * len(STEPS))(*([1] * len(STEPS)))
    return cam["ugates"]


def _ptr(cam, step):
    return ctypes.cast(ctypes.byref(flags(cam), STEPS.index(step) * ctypes.sizeof(ctypes.c_int)), ctypes.c_void_p)


def fire_flag(cam):
    """The camera's fire switch (int in cam["ugates"], kept alive by cam) for the motion gate (review fix F1)."""
    return _ptr(cam, "fire")


def attach_source(cg, cam):
    """After a camera source bin is built: gates at the head of its fire branch and its scene tap (if present)."""
    if not ENABLED:
        return
    cg.cgate_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    for step, queue_name in (("fire", "fireq"), ("scene", "sceneq")):
        q = cam["bin"].get_by_name(queue_name)
        if q is not None:
            cg.cgate_attach(ctypes.c_void_p(hash(q.get_static_pad("src"))), _ptr(cam, step))


def attach_plates(cg, cam):
    if ENABLED and cam.get("cplate"):
        cg.cplate_infer_set_enabled.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cg.cplate_infer_set_enabled(ctypes.c_void_p(cam["cplate"]), _ptr(cam, "plates"))


def apply(cam, pipeline, face_interval, log):
    """Set the camera's switches from its current desired state (start, live add, every revision)."""
    if not ENABLED:
        return
    want = needs(_bindings(cam))
    f = flags(cam)
    for i, step in enumerate(STEPS):
        f[i] = 1 if want[step] else 0
    sdet = pipeline.get_by_name(f"sdet{cam['n']}")
    if sdet is not None:
        sdet.set_property("inference-interval", int(face_interval) if want["faces"] else NEVER)
    off = [s for s in STEPS if not want[s]]
    log(f"{cam.get('name', cam['n'])}: use-case gates: on {[s for s in STEPS if want[s]]}, off {off}")
