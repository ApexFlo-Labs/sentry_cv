"""Stream-time scene windows using the shared frame ring and clip remuxer.

V9 selects windows through an explicit scene_windows binding and runs them independently of scene_search.
The optional duration defaults to 4 seconds. Candidate windows run back to back unless configured otherwise.
Only motion-change, settled, or due quiet windows are sent. JPEG evidence is the default.
SCENE_CLIPS=1 allows a full-frame clip on activity start, scene/action change or the active clip timeout.

The environment-controlled worker below retains the V8 trigger and clip rules.

V8 design (agreed with the user, see ~/Documents/scene-branch-2026-12-01):
  engine:   camera tee (before the motion gate, like the fire branch) -> videorate <= SCENE_FPS -> vapostproc (GPU) ->
            BGRx, height 224, camera aspect -> C probe (cscene.c) -> this camera's small-frame ring (shared memory).
            No frame is held on the GPU; no 1080p copy.
  camera event process: a thread follows the ring, keeps copies of the newest frames and closes one SceneWindow every
            SCENE_WINDOW_S seconds of stream time (by frame timestamps). A SceneWindow OWNS its frames (copied out of the
            ring), so every model and the clip use exactly the same frames, however late they run.
  models:   SigLIP2 on SCENE_SIGLIP_N frames of the window, evenly spread, and VideoMAE-small SSv2 on 16 frames (all 174
            scores), both through the shared model server on the NPU; per scope (full frame and/or zone boxes).
  clip:     the window's own compressed video (cclip.c ring, before the decoder), remuxed to MP4 by the engine - no
            decode, no re-encode; one clip per window, the window's other events point at it (clip_observation_id).
  trigger:  (user decisions 2026-12-04) each camera's own MOTION GATE: gate OFF (motion seen, frames go through,
            inference runs) -> every window is analysed and sent, as before; gate ON (no motion, frames blocked, no
            inference) -> only one window every SCENE_QUIET_S (300 s = 5 min; the first one 5 min after the gate went ON)
            - the other windows are neither analysed nor sent. The gate state comes from its quiet-frame count in the
            camera's shared-memory header (rising = gate ON). SCENE_QUIET_S=0 or MOTION_GATE=0 (gate feature off):
            every window. Event format unchanged (trigger=window).
            (user decisions 2026-12-07) after the gate, a PICTURE CHANGE check per scope (full frame, or only inside
            the zone box; change_fraction, plain pixel arithmetic, no model): only scopes whose picture changed are
            analysed and sent; each scope still goes once every SCENE_QUIET_S on its own clock. SCENE_CHANGE=0: off.
            (user decision 2026-12-08) SETTLE: the first window after a scope's picture stops changing is sent once
            (picture, no clip), so management sees the settled state (shutter fully open) in seconds, not at the next
            5-min window. SCENE_SETTLE=0: off.
  clips:    (user decisions 2026-12-07) not every window: activity starts, something changed since the last clip (scene
            vector or a clear action), or SCENE_CLIP_MAX_GAP_S (10 min) of activity without one. A window without a
            clip sends one picture (full frame: middle frame; zone: its crop). Quiet windows never carry a clip.
            SCENE_CLIP_RULE=every: a clip with every window (as before).
  2026-12-17 (user decision): clips are OFF by default (SCENE_CLIPS=0): no clip ring in the engine, every window
            sends its one picture (the no-clip path above). SCENE_CLIPS=1: clips by the rules above, as before.
  pressure: one window waits at most; if the models are still busy when the next window closes, that window is sent
            as skipped (never silently dropped).
  output:   one scene_sample per scope per window (contract sceneWindows).
Image default SCENE_WINDOWS=1 (since 553daab); windows run only for cameras whose desired state has scene_search, and
then her interval/trigger scene samples are off in that camera's event process (the windows replace them).
"""
import hashlib
import os
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass

import numpy as np

ENABLED = os.getenv("SCENE_WINDOWS") == "1"
WINDOW_S = float(os.getenv("SCENE_WINDOW_S") or 4)     # VideoMAE-small SSv2: 16 frames over 4 s (model README)
FPS = int(os.getenv("SCENE_FPS") or 5)                 # frames kept per second (VideoMAE takes 16 of the 20 in 4 s)
SIGLIP_N = int(os.getenv("SCENE_SIGLIP_N") or 1)       # SigLIP2 embeddings per window (0 = none: buffers only, S1)
ACTION = ENABLED and os.getenv("SCENE_ACTION", "1") == "1"  # VideoMAE-small SSv2 on 16 frames per window (S3)
ACTION_DEVICE = os.getenv("SCENE_ACTION_DEVICE") or "GPU"  # GPU or NPU only (user rule 2026-12-01: no model on the CPU)
if ACTION_DEVICE.upper().startswith("CPU"):
    raise RuntimeError("SCENE_ACTION_DEVICE=CPU: no model runs on the CPU (user rule); use GPU or NPU")
ACTION_DIR = None                                      # set by the engine (models folder); passed to the camera processes
ACTION_FRAMES = 16
CLIP_ASKED = os.getenv("SCENE_CLIPS", "0") == "1"  # user decision 2026-12-17: no clips sent (1 = clips as before)
CLIP = ENABLED and CLIP_ASKED
# User decisions 2026-12-04: windows follow the camera's MOTION GATE - gate OFF (motion, inference runs) -> every window
# is analysed and sent, as before; gate ON (no motion, no inference) -> only one window every QUIET_S, 5 min (the others
# are neither analysed nor sent). 0 = every window. MOTION_GATE=0 (gate feature off) -> every window.
QUIET_S = float(os.getenv("SCENE_QUIET_S") or 300)
# User decisions 2026-12-07: (1) a second check after the gate - did the picture of the scope (full frame or zone) change
# in this window? Only changed scopes are analysed and sent (plus one every QUIET_S per scope). (2) Clips only when
# activity starts, when something changed since the last clip (scene vector or clear action), or CLIP_MAX_GAP_S
# without a clip during activity; other windows send one picture instead (the existing no-clip path).
CHANGE = ENABLED and os.getenv("SCENE_CHANGE", "1") != "0"   # 0 = no picture check, every gated window (as before)
CHANGE_PIXEL = int(os.getenv("SCENE_CHANGE_PIXEL") or 15)     # brightness step that counts as changed (as gvamotiondetect)
# share of the scope that must change. Calibrated 2026-12-07 (~/Documents/scene-change-2026-12-07): still scenes
# 0.000-0.003, a far person walking at the back of the office 0.004+, shutters moving 0.009-0.18, a flag in wind 0.003-0.007
CHANGE_AREA = float(os.getenv("SCENE_CHANGE_AREA") or 0.004)
CHANGE_GAP_S = 1.0                                            # frames compared about 1 s apart (slow shutters too)
CHANGE_WIDTH = 128                                            # the check's picture width (pixels)
# user decision 2026-12-08: one "settled" window per scope when its picture stops changing (passive: no clip, no start)
SETTLE = CHANGE and os.getenv("SCENE_SETTLE", "1") != "0"
PASSIVE = ("quiet", "settle")  # scope reasons that are not activity
CLIP_RULE = os.getenv("SCENE_CLIP_RULE") or "change"          # change = rules above; every = a clip with every window
CLIP_START_GAP = 2           # activity "starts" when no window of the camera was analysed for change in the 2 before
CLIP_SIM = float(os.getenv("SCENE_CLIP_SIM") or 0.85)         # scene vector cosine to the last clip's below this = new
CLIP_ACTION = float(os.getenv("SCENE_CLIP_ACTION") or 0.30)   # VideoMAE top score at/above this = a clear action
CLIP_MAX_GAP_S = float(os.getenv("SCENE_CLIP_MAX_GAP_S") or 600)  # activity without a clip this long -> one anyway
GATE_OPEN_AFTER_S = 2.5  # the quiet-frame count is published once a second: no rise for 2.5 s = gate OFF (frames go through)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255  # VideoMAE preprocessor_config.json (ImageNet)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255
HEIGHT = int(os.getenv("SCENE_HEIGHT") or 224)        # window frame height; 448 gives zone crops (scope geometry) detail
MAX_W = HEIGHT * 528 // 224                            # up to 21:9
SLOTS = int(os.getenv("SCENE_SLOTS") or 16)            # ring slack for the reader thread (~3 s at 5 fps)
V9_HEIGHT, V9_FPS = 224, 5
CLIP_TAIL_ROUNDING_NS = 1  # integer PTS + frame duration can land one tick before the candidate boundary
SLOT_BYTES = max(MAX_W * HEIGHT, 528 * V9_HEIGHT) * 4
HDR = 1024


CLIP_MAX = 12 << 20          # one window's MP4 handed engine -> camera process (shared memory, after the frame slots)
CLIP_RING = 24 << 20         # compressed video kept per camera in the engine (C ring; ~15 s or more at camera bitrates)
CLIP_UNITS = 4096            # as cclip.c
# scene shared-memory header int64 slots for the clip request/response (cscene.c uses [0..4])
H_REQ, H_START, H_END, H_RESP, H_STATUS, H_SIZE, H_CSTART, H_CEND, H_W, H_H = 16, 17, 18, 20, 21, 22, 23, 24, 25, 26
H_SOURCE_START = 27  # last frame sequence before the current source was linked
ENGINE_V9 = False


def v9_binding(bindings):
    return next((b for b in bindings if b.get("app") == "scene_windows"), None)


def camera_clips(cam):
    if not ENGINE_V9 or "config" not in cam:
        return clips_on()
    bindings = cam["config"]["analytics"]["v8_events"]["v8"]["bindings"]
    binding = v9_binding(bindings)
    return bool(binding and binding["scene_windows"].get("video_enabled", CLIP_ASKED))


def clips_on():
    """Clip ring + clips: only with SCENE_CLIPS=1, for V8 scene windows and V9 scene_windows alike (2026-12-17)."""
    return CLIP or (ENGINE_V9 and CLIP_ASKED)


def engine_enabled():
    return ENGINE_V9 or ENABLED


def ring_bytes():
    return HDR + SLOTS * (64 + SLOT_BYTES) + (CLIP_MAX if clips_on() else 0)


def clip_offset():
    return HDR + SLOTS * (64 + SLOT_BYTES)


def clip_source(src, cam=None):
    """Scene windows on: the camera's compressed stream is parsed once and split BEFORE the decoder: one copy to the
    decoder as before, one to the clip ring (cclip.c). Off: the source is unchanged."""
    if not camera_clips(cam or {}) or not src.endswith(" ! decodebin3"):
        return src
    return (src[:-len(" ! decodebin3")] + " ! parsebin ! capsfilter caps=\"video/x-h264;video/x-h265\" ! tee name=ct "
            "! queue name=ctq max-size-buffers=64 max-size-bytes=0 max-size-time=0 ! decodebin3")


def _clip_tail(cam=None):
    return (" ct. ! queue name=clipq leaky=downstream max-size-buffers=256 max-size-bytes=0 max-size-time=0 "
            "! fakesink name=clipsink sync=false async=false enable-last-sample=false") if camera_clips(cam or {}) else ""


# ---------------- engine side (integrate9.py, patched by scene_patch.py) ----------------
def has_scene_search(bindings):
    """Windows run for a camera whose desired state has a scene_search use case, full frame or zones (contract sceneWindows)."""
    return any(b.get("app") == "scene_search" for b in bindings or [])


def wants(cam):
    """Engine side: does this camera get the scene tap? Every camera when SCENE_WINDOWS=1, so the scene_search use
    case can be switched on and off live: usecase_gates.py drops the tap's frames at its head while the use case is off
    (no GPU scaling, no copies). The camera's window thread only runs where the use case is on (start_worker)."""
    return engine_enabled()


def source_tap(cam):
    """Extra branch of the camera source bin (after its tee t, before the motion gate); empty if not wanted."""
    if not wants(cam):
        return ""
    fps, height = (V9_FPS, V9_HEIGHT) if ENGINE_V9 else (FPS, HEIGHT)
    return (f" t. ! queue name=sceneq leaky=downstream max-size-buffers=2 ! videorate drop-only=true skip-to-first=true max-rate={fps} "
            f"! vapostproc ! video/x-raw,format=BGRx,height={height},pixel-aspect-ratio=1/1 "  # square pixels: width follows the
            f"! queue name=scenetail leaky=downstream max-size-buffers=2"  # camera aspect (1080p -> 398x224; without it 1920x224)
            + _clip_tail(cam))


def sink_element(n):
    return f"queue name=sin{n} leaky=downstream max-size-buffers=2 ! fakesink name=ssink{n} sync=false async=false enable-last-sample=false"


def engine_ring(cg, pipeline, n):
    """Shared memory ring + C writer on fakesink ssink<n> for camera n; returns (shm, ring handle)."""
    import ctypes
    from multiprocessing import shared_memory
    cg.cscene_new.restype = ctypes.c_void_p
    cg.cscene_new.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long]
    cg.cscene_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cg.cscene_reset.argtypes = [ctypes.c_void_p]
    shm = shared_memory.SharedMemory(create=True, size=(clip_offset() + CLIP_MAX if ENGINE_V9 else ring_bytes()))
    np.ndarray((HDR // 8,), dtype=np.int64, buffer=shm.buf)[:] = 0
    ring = cg.cscene_new(ctypes.addressof(ctypes.c_char.from_buffer(shm.buf)), SLOTS, SLOT_BYTES)
    pad = pipeline.get_by_name(f"ssink{n}").get_static_pad("sink")
    cg.cscene_attach(ctypes.c_void_p(ring), ctypes.c_void_p(hash(pad)))
    return shm, ring


def link_source(Gst, pipeline, cam, cg, drop_eos, log):
    """After the camera source bin is added: ghost pad 'scene' -> sin<n>, size read again (camera may have changed)."""
    import ctypes
    if ENGINE_V9:
        h = np.ndarray((HDR // 8,), dtype=np.int64, buffer=cam["scene_shm"].buf)
        h[H_SOURCE_START] = h[0]
    ghost = Gst.GhostPad.new("scene", cam["bin"].get_by_name("scenetail").get_static_pad("src"))
    cam["bin"].add_pad(ghost)
    ghost.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, drop_eos, None)
    # a camera added live has its branch in its own bin: reach the scene sink through that bin's ghost pad
    holder = cam.get("sceneq") or pipeline.get_by_name(f"sin{cam['n']}")
    cam["ssink"] = holder.get_static_pad("sink") if "sceneq" not in cam else holder.get_static_pad("scene_sink")
    result = ghost.link(cam["ssink"])
    if result != Gst.PadLinkReturn.OK:
        log(f"{cam['name']}: scene link failed: {result.value_nick}")
    cg.cscene_reset(ctypes.c_void_p(cam["cscene"]))
    clipsink = cam["bin"].get_by_name("clipsink")
    if clipsink is not None:  # compressed-video ring of this camera (kept across source rebuilds, reset)
        cg.cclip_new.restype = ctypes.c_void_p
        cg.cclip_new.argtypes = [ctypes.c_long]
        cg.cclip_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cg.cclip_reset.argtypes = [ctypes.c_void_p]
        cg.cclip_collect.restype = ctypes.c_long
        cg.cclip_collect.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_long,
                                     ctypes.c_void_p, ctypes.c_long]
        if "cclip" not in cam:
            cam["cclip"] = cg.cclip_new(CLIP_RING)
        cg.cclip_reset(ctypes.c_void_p(cam["cclip"]))
        cg.cclip_attach(ctypes.c_void_p(cam["cclip"]), ctypes.c_void_p(hash(clipsink.get_static_pad("sink"))))
        _clip_server(Gst, cg, cam, log)


_CLIP_CAMS = {}


def _clip_server(Gst, cg, cam, log):
    """Engine: one thread answers every camera's clip requests (a request per window, at most one open per camera)."""
    _CLIP_CAMS[cam["n"]] = cam
    if _CLIP_CAMS.get("_thread"):
        return
    import threading
    t = threading.Thread(target=_serve_clips, args=(Gst, cg, log), name="scene-clips", daemon=True)
    _CLIP_CAMS["_thread"] = t
    t.start()


def _serve_clips(Gst, cg, log):
    import ctypes
    import tempfile
    out = np.empty(CLIP_MAX, dtype=np.uint8)
    meta = np.empty(5 * CLIP_UNITS, dtype=np.int64)
    tmp = tempfile.mkdtemp(prefix="scene-clips-")
    served = failed = 0
    last_log = time.time()
    while True:
        busy = False
        for n, cam in list(_CLIP_CAMS.items()):
            if n == "_thread" or cam.get("scene_shm") is None or cam.get("bin") is None:
                continue
            h = np.ndarray((HDR // 8,), dtype=np.int64, buffer=cam["scene_shm"].buf)
            seq = int(h[H_REQ])
            if seq <= cam.get("clip_done", 0):
                continue
            busy = True
            start, end = int(h[H_START]), int(h[H_END])
            status, size, cs, ce, w, hh = -9, 0, 0, 0, 0, 0
            try:
                k = -2
                for _ in range(20):  # the end of the window may still be on its way (decode order): wait up to ~1 s
                    k = cg.cclip_collect(ctypes.c_void_p(cam["cclip"]), start, end, out.ctypes.data, CLIP_MAX,
                                         meta.ctypes.data, CLIP_UNITS)
                    if k != -2:
                        break
                    time.sleep(0.05)
                if k > 0:
                    body, cs, ce, w, hh = _mux(Gst, cam, out, meta, k, f"{tmp}/{n}.mp4")
                    size = len(body)
                    if size > CLIP_MAX:
                        status = -3
                    else:
                        np.ndarray((size,), dtype=np.uint8, buffer=cam["scene_shm"].buf, offset=clip_offset())[:] = \
                            np.frombuffer(body, dtype=np.uint8)
                        status = k
                else:
                    status = k
            except Exception as exc:  # noqa: BLE001
                status = -9
                if failed < 5:
                    log(f"{cam.get('name')}: scene clip failed: {type(exc).__name__}: {exc}")
            served += status > 0
            failed += status <= 0
            h[H_STATUS], h[H_SIZE], h[H_CSTART], h[H_CEND], h[H_W], h[H_H] = status, size, cs, ce, w, hh
            cam["clip_done"] = seq
            h[H_RESP] = seq  # last: the camera process reads the fields after seeing its sequence here
        if time.time() - last_log >= 30:
            last_log = time.time()
            log(f"scene clips: served {served}, failed {failed}")
        if not busy:
            time.sleep(0.02)


def _mux(Gst, cam, out, meta, k, path):
    """Remux k compressed units (no decode, no re-encode) into an MP4; returns (bytes, start_pts, end_pts, w, h)."""
    caps = cam["bin"].get_by_name("clipsink").get_static_pad("sink").get_current_caps()
    st = caps.get_structure(0)
    parser = "h265parse" if st.get_name() == "video/x-h265" else "h264parse"
    ok_w, w = st.get_int("width")
    ok_h, hh = st.get_int("height")
    units = meta[:5 * k].reshape(k, 5)
    pts, dts = units[:, 0], units[:, 1]
    first_pts = int(pts[pts >= 0].min())  # the clip's first shown frame (reported start)
    # shift by the earliest timestamp of ANY kind: with B-frames a keyframe is decoded before it is shown (dts < pts);
    # shifting by the first pts dropped that keyframe's dts, the muxer guessed one and wrote a negative decode step
    # (2026-12-02: players showed the clips blank; ffmpeg/OpenCV clip it silently)
    base = int(min(first_pts, int(dts[dts >= 0].min()) if (dts >= 0).any() else first_pts))
    pipe = Gst.parse_launch(f"appsrc name=src format=time ! {parser} ! mp4mux ! filesink location={path}")
    src = pipe.get_by_name("src")
    src.set_property("caps", caps)
    pipe.set_state(Gst.State.PLAYING)
    off, end_pts = 0, first_pts
    for p, d, dur, key, size in units:
        buf = Gst.Buffer.new_wrapped(out[off:off + size].tobytes())
        off += int(size)
        buf.pts = int(p - base) if p >= 0 else Gst.CLOCK_TIME_NONE
        buf.dts = int(d - base) if d >= 0 else Gst.CLOCK_TIME_NONE
        if dur >= 0:
            buf.duration = int(dur)
            end_pts = max(end_pts, int(p + dur))
        else:
            end_pts = max(end_pts, int(p))
        if not key:
            buf.set_flags(Gst.BufferFlags.DELTA_UNIT)
        src.emit("push-buffer", buf)
    src.emit("end-of-stream")
    msg = pipe.get_bus().timed_pop_filtered(5 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    pipe.set_state(Gst.State.NULL)
    if msg is None or msg.type == Gst.MessageType.ERROR:
        raise RuntimeError("mp4 remux failed" if msg is None else msg.parse_error()[0].message)
    with open(path, "rb") as f:
        body = f.read()
    return body, first_pts, end_pts, int(w if ok_w else 0), int(hh if ok_h else 0)


def worker_paths(cam, requests, responses):
    """Extra entries for the camera's event process: its ring and its own model-server response queue."""
    if not engine_enabled():
        return {}
    return {"scene_shm": cam["scene_shm"].name, "scene_server": (requests, responses[cam["name"] + "#scene"]),
            "scene_action_dir": ACTION_DIR, "scene_clips": camera_clips(cam)}


def action_input(crops):
    """Model server side: 16 uint8 RGB 224x224 crops (16, 224, 224, 3) -> float32 (1, 16, 3, 224, 224), normalized as
    the model's preprocessor (scale /255, ImageNet mean/std). Done here so the camera sends 2.4 MB, not 9.6 MB."""
    x = (crops.astype(np.float32) - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)[None])


def action_crops(frames):
    """Camera side: 16 frames evenly spread over the window, each centre-cropped to 224x224 (the model's preprocessing:
    shortest side 224 - the ring already has height 224 - then centre crop), BGR -> RGB, uint8."""
    import cv2
    idx = np.linspace(0, len(frames) - 1, ACTION_FRAMES).round().astype(int)
    out = np.empty((ACTION_FRAMES, 224, 224, 3), dtype=np.uint8)
    for k, i in enumerate(idx):
        f = frames[i][2]
        h, w = f.shape[:2]
        if min(h, w) != 224:
            s = 224 / min(h, w)
            f = cv2.resize(f, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_LINEAR)
            h, w = f.shape[:2]
        y0, x0 = (h - 224) // 2, (w - 224) // 2
        out[k] = f[y0:y0 + 224, x0:x0 + 224, ::-1]
    return out, [frames[i][0] for i in idx]


def response_queues(ctx, cams):
    return {c["name"] + "#scene": ctx.Queue() for c in cams} if engine_enabled() else {}


# ---------------- camera event process side ----------------
class Ring:
    """Reads new frames from the small-frame ring (copies; BGRx -> BGR)."""

    def __init__(self, shm_name):
        from multiprocessing import shared_memory
        self.shm = shared_memory.SharedMemory(name=shm_name)
        self.h = np.ndarray((HDR // 8,), dtype=np.int64, buffer=self.shm.buf)
        self.last = 0
        self.missed = 0

    def read_new(self):
        newest = int(self.h[0])
        out = []
        if newest <= self.last:
            return out
        if newest - self.last > SLOTS - 1:  # fell behind: the oldest slots were overwritten
            self.missed += newest - self.last - (SLOTS - 1)
            self.last = newest - (SLOTS - 1)
        for n in range(self.last + 1, newest + 1):
            off = HDR + (n % SLOTS) * (64 + SLOT_BYTES)
            sh = np.ndarray((5,), dtype=np.int64, buffer=self.shm.buf, offset=off)
            if int(sh[0]) != n:
                self.missed += 1
                continue
            pts, t_real, w, h = int(sh[1]), int(sh[2]), int(sh[3]), int(sh[4])
            frame = np.ndarray((h, w, 4), dtype=np.uint8, buffer=self.shm.buf, offset=off + 64)[:, :, :3].copy()
            if int(sh[0]) != n:  # overwritten while copying
                self.missed += 1
                continue
            out.append((pts, t_real, frame))
        self.last = newest
        return out


class SceneWindow:
    """One analysed time window: the source of truth for its embeddings, action scores and clip."""
    __slots__ = ("window_id", "camera", "start_pts", "end_pts", "start_real", "end_real", "frames", "siglip", "ms",
                 "action", "action_pts", "status", "clip", "zones", "todo", "starts", "clip_why", "boxes", "clip_commit")

    def __init__(self, camera, frames, start_pts, end_pts):
        self.window_id = str(uuid.uuid4())
        self.camera = camera
        self.start_pts, self.end_pts = start_pts, end_pts
        self.frames = frames                     # [(pts, t_real_ns, BGR frame)] owned by this window
        self.start_real, self.end_real = frames[0][1], frames[-1][1]
        self.siglip = []                         # [(pts, vector)]
        self.action = None                       # all action scores (softmax over the model's labels), or None
        self.action_pts = []                     # timestamps of the 16 frames VideoMAE saw
        self.ms = {}
        self.status = "analysed"                 # or "skipped_pressure" (contract: reported, never silently dropped)
        self.clip = None                         # (mp4 bytes, start_pts, end_pts, width, height) from the engine
        self.zones = {}                          # zone id -> {"box", "siglip", "action", "action_pts"} (scope geometry)
        self.todo = {None: "every"}              # scope (None = full frame, else zone id) -> why it is analysed
        self.starts = False                      # first active window after a quiet time (activity starts)
        self.clip_why = None                     # why this window carries a clip (start/scene/action/long/every)
        self.boxes = {None: None}                # scope -> box when the window was planned (review fix S4)
        self.clip_commit = None                  # (scope -> (vector, top action), wall time): applied once sent (S1)


def pick(n, k):
    """k indices spread evenly over n frames (first .. last)."""
    if k <= 0 or n == 0:
        return []
    if k == 1:
        return [n // 2]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def zone_box(poly):
    """Zone polygon (normalized points) -> its bounding box (x1, y1, x2, y2), normalized."""
    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    return max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys))


def scopes(bindings, zones):
    """What one window is analysed on: None = the full frame, else a zone id -> its box. Each scope once, however many
    scene_search bindings share it (her V8 rule: one binding per zone or full frame, vectors shared)."""
    out = {}
    for b in bindings or []:
        if b.get("app") != "scene_search":
            continue
        if b.get("scope") == "geometry":
            for z in b.get("geometry_ids") or []:
                poly = ((zones or {}).get(z) or {}).get("poly")
                if poly:
                    out[z] = zone_box(poly)
        else:
            out[None] = None
    return out


def crop(frame, box):
    if box is None:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(round(box[2] * w)), int(round(box[3] * h))
    return frame[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]


def change_fraction(frames, box=None, fps=None):
    """Picture-change check (user decision 2026-12-07; no model, CPU arithmetic on the window's own small frames): the
    largest share of the scope's pixels whose brightness changed by more than CHANGE_PIXEL between two frames about
    CHANGE_GAP_S apart. 0.0 = nothing moved in this scope during the window."""
    import cv2
    if len(frames) < 2:
        return 0.0
    gray = []
    for _, _, f in frames:
        g = cv2.cvtColor(np.ascontiguousarray(crop(f, box)), cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if w > CHANGE_WIDTH:  # same detail for every scope size; also evens out sensor noise
            g = cv2.resize(g, (CHANGE_WIDTH, max(2, round(h * CHANGE_WIDTH / w))), interpolation=cv2.INTER_AREA)
        gray.append(cv2.GaussianBlur(g, (3, 3), 0))
    gap = max(1, round(CHANGE_GAP_S * (FPS if fps is None else fps)))
    if fps is not None:
        gap = min(gap, len(gray) - 1)
    best = 0.0
    for i in range(len(gray) - gap):
        best = max(best, float(np.count_nonzero(cv2.absdiff(gray[i], gray[i + gap]) > CHANGE_PIXEL)) / gray[i].size)
    return best


def settings(bindings, zones=None):
    """User decision 2026-12-01: the desired state only gives scene_search's (optional) sample_interval_seconds = how
    often a window starts; absent or shorter than a window -> back-to-back windows. Everything else is the CV's
    (image settings): window length, SigLIP2 vectors per window, action scores, clip."""
    given = [float(b["sample_interval_seconds"]) for b in bindings or []
             if b.get("app") == "scene_search" and b.get("sample_interval_seconds")]
    interval = min(given) if given else None  # several scene_search bindings: the most frequent one sets the pace
    return {"window_s": WINDOW_S, "siglip_n": SIGLIP_N, "action": ACTION, "clip": CLIP, "scopes": scopes(bindings, zones),
            "interval_s": max(WINDOW_S, float(interval)) if interval else WINDOW_S,
            "from": f"interval {interval:g} s from desired state" if interval else "no interval: back-to-back",
            "quiet_s": QUIET_S}


class Windows(threading.Thread):
    def __init__(self, name, paths, conf=None):
        super().__init__(name=f"scene-{name}", daemon=True)
        self.name_ = name
        self.conf = conf or settings([])
        self.stopped = False
        self.ring = Ring(paths["scene_shm"])
        self.siglip = None
        if self.conf["siglip_n"] > 0 and paths.get("scene_server") is not None:
            from model_server import make_extractors
            requests_q, response_q = paths["scene_server"]
            _, self.siglip, _ = make_extractors(name + "#scene", requests_q, response_q, paths["model_info"])
        self.action = None
        self.labels = []
        if self.conf["action"] and paths.get("scene_server") is not None and paths.get("scene_action_dir"):
            import json
            from model_server import Remote
            requests_q, response_q = paths["scene_server"]
            self.action = Remote("action", name + "#scene", requests_q, response_q)  # same reply channel, one call at a time
            raw = json.load(open(f"{paths['scene_action_dir']}/labels.json", encoding="utf-8"))
            self.labels = [raw[str(i)] for i in range(len(raw))] if isinstance(raw, dict) else list(raw)
        self.frames = deque()
        self.win_start = None
        self.pending = None
        self.cv = threading.Condition()
        self.stats = {"windows": 0, "analysed": 0, "skipped_busy": 0, "gaps": 0, "frames": 0, "siglip": 0, "ms_siglip": 0.0,
                      "ms_window": 0.0, "action": 0, "ms_action": 0.0, "sent": 0, "sent_skipped": 0, "send_errors": 0,
                      "clips": 0, "clip_failed": 0, "clip_bytes": 0, "ms_clip": 0.0,
                      "triggered": 0, "quiet_sent": 0, "quiet_not_sent": 0, "unchanged": 0, "scopes_run": 0,
                      "scopes_unchanged": 0, "clip_start": 0, "clip_scene": 0, "clip_action": 0, "clip_long": 0,
                      "clip_none": 0, "settle": 0}
        self.active_real = 0.0           # wall time (s) the motion gate was last seen open (set by emit, camera main loop)
        self.last_sent = {}              # scope -> wall time (s) its last window started (quiet clock, per scope)
        self.moving = {}                 # scope -> its last window was sent for change (the next still one = settle)
        self.slot = 0                    # window slots closed so far (reader thread)
        self.last_active_slot = -10**9   # slot of the last window analysed because of change (activity)
        self.start_pending = False       # an activity-start window was skipped under pressure: the next one is the start
        self.clip_ref = {}               # scope -> (unit scene vector, top action index) at the last clip
        self.last_clip_real = -1e18      # wall time (s) of the last clip's window
        self.last_clip_info = ""
        self.clip_detail = ""            # why the last clip decision said yes (logged with the clip)
        self.quiet_total = None          # the gate's quiet-frame count last seen
        self.quiet_rise_real = 0.0       # wall time (s) that count last rose (= the gate was quiet)
        self.done = queue.Queue(maxsize=64)  # finished windows -> the camera's main loop (the only thread using her V8 code)
        # review fixes 2026-12-09 (S1-S6); hand-overs between threads under self.cv, clip references under ref_lock
        self.ref_lock = threading.Lock()  # clip_ref / last_clip_real: read by the models thread, set by the main loop
        self.start_owed = False           # models thread: an activity start whose clip could not be made yet (S2)
        self.resettle = set()             # scopes whose settled window was lost to a model error: send it again (S3)
        self.reader_resets = set()        # scopes changed by a revision / stream restart: fresh quiet+settle state (S5/S6)
        self.model_resets = set()         # the same for the clip references ("*" = all scopes)
        self.last_top = ""
        self.models = threading.Thread(target=self._models, name=f"scene-models-{name}", daemon=True)

    def stop(self):
        """scene_search removed live: the thread ends; a window being analysed is finished and still sent."""
        self.stopped = True
        with self.cv:
            self.cv.notify_all()

    def run(self):
        self.models.start()
        last_log = time.time()
        while not self.stopped:
            for pts, t_real, frame in self.ring.read_new():
                if self.frames and pts < self.frames[-1][0]:  # camera source rebuilt: timestamps restart
                    self.frames.clear()
                    self.win_start = None
                    self._new_stream()
                self.frames.append((pts, t_real, frame))
                if self.win_start is None:
                    self.win_start = pts
                self._close_windows(pts)
            while self.frames and self.win_start is not None and self.frames[0][0] < self.win_start:
                self.frames.popleft()
            if time.time() - last_log >= 30:
                last_log = time.time()
                s = self.stats
                n = max(s["analysed"], 1)
                print(f"{time.strftime('%T')} {self.name_}: scene windows {s['windows']} (analysed {s['analysed']}, skipped busy "
                      f"{s['skipped_busy']}, gaps {s['gaps']}; triggered {s['triggered']}, quiet sent {s['quiet_sent']}, "
                      f"quiet not sent {s['quiet_not_sent']}), frames/window {s['frames'] / max(s['windows'], 1):.1f}, "
                      f"SigLIP2 {s['siglip']} ({s['ms_siglip'] / max(s['siglip'], 1):.0f} ms each), VideoMAE {s['action']} "
                      f"({s['ms_action'] / max(s['action'], 1):.0f} ms each, last top: {self.last_top}), window done in "
                      f"{s['ms_window'] / n:.0f} ms, ring missed {self.ring.missed} | sent {s['sent']} "
                      f"(skipped reported {s['sent_skipped']}, errors {s['send_errors']}) | clips {s['clips']} "
                      f"({s['clip_bytes'] / max(s['clips'], 1) / 1e6:.2f} MB, {s['ms_clip'] / max(s['clips'], 1):.0f} ms each), "
                      f"clip failed {s['clip_failed']} | picture check: unchanged windows {s['unchanged']}, scopes run "
                      f"{s['scopes_run']}, scopes unchanged {s['scopes_unchanged']}, settled {s['settle']} | clip why: start {s['clip_start']}, "
                      f"scene {s['clip_scene']}, action {s['clip_action']}, long {s['clip_long']}, none {s['clip_none']}"
                      f"{' (' + self.last_clip_info + ')' if self.last_clip_info else ''}", flush=True)
            time.sleep(0.05)

    def _close_windows(self, newest_pts):
        span = int(self.conf["window_s"] * 1e9)
        while newest_pts >= self.win_start + span:
            end = self.win_start + span
            frames = [f for f in self.frames if self.win_start <= f[0] < end]
            self.slot += 1
            boxes = dict(self.conf.get("scopes") or {None: None})  # S4: the boxes this window is checked and analysed on
            todo = self._plan(frames, boxes) if frames else None  # {} = nothing to analyse (counted in _plan)
            if not frames:
                self.stats["gaps"] += 1
            elif todo:
                window = SceneWindow(self.name_, frames, self.win_start, end)
                window.todo, window.boxes = todo, boxes
                active = any(why not in PASSIVE for why in todo.values())  # analysed because of motion + picture change
                if active:
                    window.starts = self.slot - self.last_active_slot > CLIP_START_GAP or self.start_pending
                    self.start_pending = False
                    self.last_active_slot = self.slot
                self.stats["windows"] += 1
                self.stats["frames"] += len(frames)
                with self.cv:
                    if self.pending is not None:  # models still busy with the previous window: this one is skipped
                        self.stats["skipped_busy"] += 1
                        window.status = "skipped_pressure"
                        window.frames = window.frames[len(window.frames) // 2:len(window.frames) // 2 + 1]  # keep times only
                        self.start_pending = self.start_pending or window.starts  # its start clip: next active window
                        for zone, why in todo.items():  # its settled picture was not analysed: the next window is
                            if why == "settle":
                                self.moving[zone] = True
                        self._hand_over(window)
                    else:
                        self.pending = window
                        self.cv.notify()
            self.win_start += int(self.conf["interval_s"] * 1e9)  # next window: management's interval (>= window length)
            if newest_pts - self.win_start > 2 * span:  # long gap in the stream: restart at the newest frame
                # review fix S6: the gap counts as windows without activity (the next active window is a start)
                self.slot += max(0, (newest_pts - self.win_start) // int(self.conf["interval_s"] * 1e9))
                self.win_start = newest_pts

    def gate_seen(self, quiet_total, now=None):
        """Camera main loop: the motion gate's quiet-frame count (None: no gate -> always open). The count rises while
        the gate keeps frames from the models; no rise for GATE_OPEN_AFTER_S -> the gate is open (motion, inference)."""
        now = time.time() if now is None else now
        if quiet_total is not None:
            if self.quiet_total is not None and quiet_total > self.quiet_total:
                self.quiet_rise_real = now
            self.quiet_total = quiet_total
            if now - self.quiet_rise_real < GATE_OPEN_AFTER_S:
                return
        self.active_real = now  # a float: the window thread reads it, no lock needed

    def _new_stream(self):
        """review fix S6 (reader thread): the camera's stream restarted - activity, settle and clip comparisons start
        over (the next active window is a start with its clip)."""
        self.last_active_slot = -10**9
        self.moving.clear()
        with self.cv:
            self.model_resets.add("*")

    def reset_scopes(self, zones):
        """review fix S5 (camera main loop, revision): scopes added, removed or with a new box start fresh - their first
        window goes as a quiet one, no settle from the old box, no clip comparison with the old box."""
        with self.cv:
            self.reader_resets |= set(zones)
            self.model_resets |= set(zones)

    def _plan(self, frames, boxes=None):
        """Which scopes this window analyses and sends (user decisions 2026-12-04 / 2026-12-07), scope -> why:
          check 1, the camera MOTION GATE: open during the window (or < 1 s before it);
          check 2, the PICTURE CHANGE of the scope (full frame, or only inside the zone box): change_fraction >= CHANGE_AREA;
          both yes -> "change". Not changed, but the scope's previous window was -> "settle" (2026-12-08, once: the
          settled picture). Otherwise the scope still goes once every quiet_s (its own clock) -> "quiet".
        SCENE_QUIET_S=0: the gate is not asked and there is no quiet window. SCENE_CHANGE=0: no picture check (gate only,
        as before 2026-12-07). Returns {} when nothing goes (counted)."""
        with self.cv:  # hand-overs from the other threads (S3, S5, S6)
            resets, self.reader_resets = self.reader_resets, set()
            resettle, self.resettle = self.resettle, set()
        for zone in resets:
            self.last_sent.pop(zone, None)
            self.moving.pop(zone, None)
        for zone in resettle:
            self.moving[zone] = True
        start_real = frames[0][1] / 1e9
        quiet_s = self.conf.get("quiet_s") or 0
        gate_open = quiet_s <= 0 or self.active_real >= start_real - 1.0
        out = {}
        for zone, box in (boxes if boxes is not None else (self.conf.get("scopes") or {None: None})).items():
            if gate_open:
                if not CHANGE:
                    out[zone] = "gate"
                elif change_fraction(frames, box) >= CHANGE_AREA:
                    out[zone] = "change"
                else:
                    self.stats["scopes_unchanged"] += 1
            if zone not in out and SETTLE and self.moving.get(zone):
                out[zone] = "settle"  # gate open or not: the picture stopped changing
                self.stats["settle"] += 1
            self.moving[zone] = out.get(zone) == "change"
            if zone not in out and quiet_s > 0 and start_real - self.last_sent.get(zone, -1e18) >= quiet_s:
                out[zone] = "quiet"
            if zone in out:  # the scope's quiet clock restarts: its next quiet window quiet_s after this one
                self.last_sent[zone] = start_real
        if any(why not in PASSIVE for why in out.values()):
            self.stats["triggered"] += 1
        elif out:
            self.stats["quiet_sent"] += 1
        elif gate_open:
            self.stats["unchanged"] += 1      # motion somewhere, but no scope's picture changed (parked car, people still)
        else:
            self.stats["quiet_not_sent"] += 1
        self.stats["scopes_run"] += len(out)
        return out

    def _models(self):
        while not self.stopped:
            with self.cv:
                while self.pending is None and not self.stopped:
                    self.cv.wait(1.0)
                window = self.pending
            if window is None:
                return
            t0 = time.perf_counter()
            with self.cv:
                resets, self.model_resets = self.model_resets, set()
            if resets:  # S5/S6: no clip comparison with an old box / an old stream
                with self.ref_lock:
                    for zone in (list(self.clip_ref) if "*" in resets else resets):
                        self.clip_ref.pop(zone, None)
            try:
                for zone, box in window.boxes.items():  # S4: the boxes the window was planned on
                    if zone not in window.todo:
                        continue  # this scope's picture did not change (and its quiet window is not due)
                    r = {"box": box, "siglip": [], "action": None, "action_pts": []}
                    frames = [(pts, tr, crop(f, box)) for pts, tr, f in window.frames]  # views: the zone's box only
                    if self.siglip is not None:
                        for i in pick(len(frames), self.conf["siglip_n"]):
                            pts, _, frame = frames[i]
                            t = time.perf_counter()
                            r["siglip"].append((pts, self.siglip.embed(np.ascontiguousarray(frame))))
                            self.stats["ms_siglip"] += (time.perf_counter() - t) * 1000
                            self.stats["siglip"] += 1
                    if self.action is not None and len(frames) >= 2:
                        t = time.perf_counter()
                        crops, r["action_pts"] = action_crops(frames)
                        logits = np.asarray(self.action([crops])["out"], dtype=np.float32).reshape(-1)
                        p = np.exp(logits - logits.max())
                        r["action"] = p / p.sum()  # ALL scores are kept (user: the edge decides nothing)
                        self.stats["ms_action"] += (time.perf_counter() - t) * 1000
                        self.stats["action"] += 1
                        top = int(r["action"].argmax())
                        self.last_top = (f"{zone or 'frame'}: {self.labels[top] if top < len(self.labels) else top} "
                                         f"{r['action'][top]:.2f}")
                    if zone is None:
                        window.siglip, window.action, window.action_pts = r["siglip"], r["action"], r["action_pts"]
                    else:
                        window.zones[zone] = r
                if self.conf["clip"]:
                    with self.ref_lock:
                        window.clip_why = self._clip_why(window)
                    if window.clip_why:
                        t = time.perf_counter()
                        window.clip = self._request_clip(window)
                        self.stats["ms_clip"] += (time.perf_counter() - t) * 1000
                        if window.clip is not None:
                            self.start_owed = False
                            window.clip_commit = self._clip_refs(window)  # S1: applied when the window is sent
                            print(f"{time.strftime('%T')} {self.name_}: scene clip ({window.clip_why}: "
                                  f"{self.clip_detail})", flush=True)
                        elif window.clip_why == "start":
                            self.start_owed = True  # S2: the start clip is still owed (next active window)
                    else:
                        self.stats["clip_none"] += 1  # the window sends one picture instead (its events, as before)
                self.stats["analysed"] += 1
            except Exception as exc:  # noqa: BLE001
                print(f"{time.strftime('%T')} {self.name_}: scene window error: {type(exc).__name__}: {exc}", flush=True)
                window.status = "skipped_pressure"  # not analysed: reported as such, never as an empty result
                window.clip, window.clip_commit = None, None
                self.start_owed = self.start_owed or window.starts  # S2
                with self.cv:  # S3: its settled picture was not analysed - the next window sends it
                    self.resettle.update(z for z, why in window.todo.items() if why == "settle")
            self.stats["ms_window"] += (time.perf_counter() - t0) * 1000
            self._hand_over(window)
            with self.cv:
                self.pending = None

    def _scope_results(self, window):
        """scope -> (unit scene vector or None, top action index or None, top action score) for the analysed scopes."""
        out = {}
        for zone in window.todo:
            if zone is None:
                siglip, action = window.siglip, window.action
            elif zone in window.zones:
                siglip, action = window.zones[zone]["siglip"], window.zones[zone]["action"]
            else:
                continue
            vec = None
            if siglip:
                v = np.mean([np.asarray(x, dtype=np.float32).reshape(-1) for _, x in siglip], axis=0)
                n = float(np.linalg.norm(v))
                vec = v / n if n > 0 else None
            top = int(np.argmax(action)) if action is not None else None
            out[zone] = (vec, top, float(action[top]) if top is not None else 0.0)
        return out

    def _clip_why(self, window):
        """User decisions 2026-12-07: a window carries the clip only when
          start  - activity starts (first window analysed for change after CLIP_START_GAP windows without), or
          scene  - a changed scope looks different from its picture at the last clip (scene vector cosine < CLIP_SIM), or
          action - a changed scope has a clear action (top score >= CLIP_ACTION) other than at the last clip, or
          long   - activity goes on and the last clip is CLIP_MAX_GAP_S old.
        Quiet and settled windows (nothing changing) never carry a clip. SCENE_CLIP_RULE=every: every window."""
        if CLIP_RULE == "every":
            return "every"
        changed = [z for z, why in window.todo.items() if why not in PASSIVE]
        if not changed:
            return None
        if window.starts or self.start_owed:
            self.stats["clip_start"] += 1
            self.clip_detail = "activity starts" if window.starts else "activity start (its clip could not be made then)"
            return "start"
        results = self._scope_results(window)
        notes = []
        for zone in changed:
            if zone not in results:
                continue
            vec, top, score = results[zone]
            ref = self.clip_ref.get(zone)
            if ref is None:
                self.stats["clip_scene"] += 1
                self.clip_detail = f"{zone or 'frame'}: never on a clip yet"
                return "scene"  # this scope has never been on a clip
            if vec is not None and ref[0] is not None:
                cos = float(np.dot(vec, ref[0]))
                notes.append(f"{zone or 'frame'} cos {cos:.2f}")
                if cos < CLIP_SIM:
                    self.stats["clip_scene"] += 1
                    self.clip_detail = f"{zone or 'frame'}: scene cos {cos:.2f} to the last clip (< {CLIP_SIM:g})"
                    return "scene"
            if top is not None and score >= CLIP_ACTION and top != ref[1]:
                self.stats["clip_action"] += 1
                self.clip_detail = (f"{zone or 'frame'}: action {self._label(top)} {score:.2f} "
                                    f"(last clip: {self._label(ref[1])})")
                return "action"
        self.last_clip_info = ", ".join(notes)
        if window.start_real / 1e9 - self.last_clip_real >= CLIP_MAX_GAP_S:
            self.stats["clip_long"] += 1
            self.clip_detail = f"no clip for {window.start_real / 1e9 - self.last_clip_real:.0f} s of activity"
            return "long"
        return None

    def _label(self, i):
        return "-" if i is None else (self.labels[i] if i < len(self.labels) else str(i))

    def _clip_refs(self, window):
        """Models thread: what the next windows are compared with once this window's clip went out."""
        return {zone: (vec, top) for zone, (vec, top, _) in self._scope_results(window).items()}, window.start_real / 1e9

    def commit_clip(self, window):
        """review fix S1 (camera main loop): only a clip that was handed to delivery becomes the comparison reference
        (before: set when the clip was cut, so a lost window suppressed clips for up to SCENE_CLIP_MAX_GAP_S)."""
        if window.clip_commit is None:
            return
        refs, when = window.clip_commit
        with self.ref_lock:
            self.clip_ref.update(refs)
            self.last_clip_real = when

    def _request_clip(self, window):
        """Ask the engine for the window's clip (its own compressed video, remuxed); None if it cannot be made."""
        clip = request_clip(self.ring, window.start_pts, window.end_pts)
        if clip is None:
            self.stats["clip_failed"] += 1
        else:
            self.stats["clips"] += 1
            self.stats["clip_bytes"] += len(clip[0])
        return clip

    def _hand_over(self, window):
        try:
            self.done.put_nowait(window)
        except queue.Full:  # main loop far behind: count it (the window is lost, not silently)
            self.stats["send_errors"] += 1


def request_clip(ring, start_pts, end_pts):
    h = ring.h
    seq = int(h[H_REQ]) + 1
    h[H_START], h[H_END] = start_pts, end_pts
    h[H_REQ] = seq
    deadline = time.monotonic() + 5
    while int(h[H_RESP]) != seq:
        if time.monotonic() > deadline:
            return None
        time.sleep(0.01)
    status, size = int(h[H_STATUS]), int(h[H_SIZE])
    if status <= 0 or not 0 < size <= CLIP_MAX:
        return None
    body = bytes(ring.shm.buf[clip_offset():clip_offset() + size])
    return body, int(h[H_CSTART]), int(h[H_CEND]), int(h[H_W]), int(h[H_H])


@dataclass(frozen=True)
class V9Plan:
    use_case_id: str
    revision: int
    session_id: str
    duration_ns: int
    interval_ns: int
    sample_count: int
    action_enabled: bool
    scopes: tuple
    synchronized: bool = False


def v9_plan(pipeline):
    binding = v9_binding(pipeline.bindings)
    if binding is None:
        return None
    config = binding["scene_windows"]
    duration = config["window_seconds"]
    boxes = ((None, None),) if binding["scope"] == "full_frame" else tuple(
        (zone, zone_box(pipeline.zones[zone]["poly"])) for zone in binding["geometry_ids"]
    )
    context = binding["scope"] == "geometry" and config.get("include_full_frame", False)
    if context:
        boxes = ((None, None),) + boxes
    return V9Plan(binding["use_case_id"], int(pipeline.config["config_revision"]), pipeline.session_id,
                  max(1, int(duration * 1e9)),
                  max(1, int(config.get("start_interval_seconds", duration) * 1e9)),
                  config["semantic_samples_per_window"], config["action_enabled"], boxes, bool(context and config.get("warehouse_regions")))


@dataclass
class V9Window:
    plan: V9Plan
    window_id: str
    start_pts: int
    end_pts: int
    anchor_pts: int
    anchor_utc_ns: int
    source_start: int
    frame_count: int
    frames: tuple
    reasons: dict | None = None
    starts: bool = False

    def selected_scopes(self):
        return tuple((zone, box) for zone, box in self.plan.scopes
                     if self.reasons is None or zone in self.reasons)

    def utc_seconds(self, pts):
        return (self.anchor_utc_ns + pts - self.anchor_pts) / 1e9


def sample_indices(frame_count, sample_count):
    if sample_count == 1:
        return [frame_count // 2]
    return np.linspace(0, frame_count - 1, sample_count).round().astype(int).tolist()


class V9Windows(threading.Thread):
    """Check motion per scope and analyse one selected V9 window at a time."""

    def __init__(self, name, paths):
        super().__init__(name=f"scene-v9-{name}", daemon=True)
        from model_server import Remote, make_extractors

        self.ring = Ring(paths["scene_shm"])
        self.name_ = name
        self.clip_enabled = paths.get("scene_clips", False)  # engine capability passed to the spawned worker
        requests, responses = paths["scene_server"]
        _, self.siglip, _ = make_extractors(name + "#scene", requests, responses, paths["model_info"])
        self.siglip.compiled.rid = 1 << 32
        self.action = Remote("action", name + "#scene", requests, responses)
        self.action.rid = 1 << 40
        self.input = (None, int(self.ring.h[0]))
        self.plan = None
        self.frames = []
        self.start_pts = None
        self.last_pts = None
        self.active_real = float("-inf")
        self.quiet_total = None
        self.quiet_rise_real = 0.0
        self.motion_gate = os.getenv("MOTION_GATE", "1") != "0"
        self.picture_check = os.getenv("SCENE_CHANGE", "1") != "0"
        self.send_settle = self.picture_check and os.getenv("SCENE_SETTLE", "1") != "0"
        self.last_sent = {}
        self.moving = {}
        self.last_active_pts = None
        self.clip_state = None
        self.source_start = int(self.ring.h[H_SOURCE_START])
        self.pressure = False
        self.available = True
        self.analysis_slot = threading.Semaphore(1)
        self.pending = queue.Queue(maxsize=1)
        self.done = queue.Queue(maxsize=16)
        self.stopped = threading.Event()
        self.models = threading.Thread(target=self._models, name=f"scene-v9-models-{name}", daemon=True)

    def set_plan(self, plan):
        self.input = (plan, int(self.ring.h[0]))

    def stop(self):
        self.stopped.set()

    gate_seen = Windows.gate_seen

    def _reset_activity(self):
        self.last_sent.clear()
        self.moving.clear()
        self.followups = 0
        self.last_active_pts = None
        self.clip_state = None

    def run(self):
        self.models.start()
        while not self.stopped.wait(0.05):
            plan, watermark = self.input
            source_start = int(self.ring.h[H_SOURCE_START])
            if plan is not self.plan or source_start != self.source_start:
                self.plan = plan
                self.source_start = source_start
                self.ring.last = max(self.ring.last, watermark, source_start)
                self.frames.clear()
                self.start_pts = self.last_pts = None
                self._reset_activity()
            if plan is None:
                continue
            frames = self.ring.read_new()
            if source_start == int(self.ring.h[H_SOURCE_START]):
                for frame in frames:
                    self.add_frame(frame)

    def add_frame(self, frame):
        pts = frame[0]
        if pts < 0:
            return
        if self.last_pts is not None and pts < self.last_pts:
            self.frames.clear()
            self.start_pts = None
            self._reset_activity()
        self.last_pts = pts
        if self.start_pts is None:
            self.start_pts = pts
        plan = self.plan
        end_pts = self.start_pts + plan.duration_ns
        if pts >= end_pts:
            if self.frames:
                self._close(end_pts)
            # Keep the configured start-to-start phase across intervals with no frames.
            self.start_pts += ((pts - end_pts) // plan.interval_ns + 1) * plan.interval_ns
        if self.start_pts <= pts:
            self.frames.append(frame)

    def _close(self, end_pts):
        frames, self.frames = self.frames, []
        # Use the actual first frame's arrival for both camera-gate overlap and quiet timing.
        first_real = frames[0][1] / 1e9
        gate_open = not self.motion_gate or self.active_real >= first_real - 1
        reasons = {}
        for zone, box in self.plan.scopes:
            changed = gate_open and (not self.picture_check or change_fraction(frames, box, V9_FPS) >= CHANGE_AREA)
            if changed:
                reasons[zone] = "change"
            elif self.send_settle and self.moving.get(zone):
                reasons[zone] = "settle"
            elif QUIET_S > 0 and first_real - self.last_sent.get(zone, float("-inf")) >= QUIET_S:
                reasons[zone] = "quiet"
            self.moving[zone] = changed
        if self.plan.synchronized and (reasons or getattr(self, "followups", 0)):
            if "change" in reasons.values():
                reason, self.followups = "change", 2
            elif "quiet" in reasons.values() and not getattr(self, "followups", 0):
                reason, self.followups = "quiet", 1
            else:
                reason, self.followups = "settle", max(0, getattr(self, "followups", 0) - 1)
            reasons = {zone: reason for zone, _ in self.plan.scopes}
        if not reasons:
            return
        for zone in reasons:
            self.last_sent[zone] = first_real
        active = "change" in reasons.values()
        starts = active and (self.last_active_pts is None or
                             self.start_pts - self.last_active_pts > CLIP_START_GAP * self.plan.interval_ns)
        if active:
            self.last_active_pts = self.start_pts
        # 2026-12-17 one time rule (as _emit_window): times hang off the window's LAST frame (stream spacing back from
        # it). Anchored on the first frame, a burst after a (re)connect put the window end seconds in the future.
        last = frames[-1]
        window = V9Window(self.plan, str(uuid.uuid4()), self.start_pts, end_pts, last[0], last[1],
                          self.source_start, len(frames), (), reasons, starts)
        if self.pressure or not self.analysis_slot.acquire(blocking=False):
            for zone, reason in reasons.items():
                if reason == "settle":
                    self.moving[zone] = True  # retry the final state after the analysis slot clears
            self._completed(window)
        else:
            window.frames = tuple(frames)
            self.pending.put_nowait(window)

    def _models(self):
        while not self.stopped.is_set():
            try:
                window = self.pending.get(timeout=0.2)
            except queue.Empty:
                continue
            clip, results = None, None
            try:
                results = self._analyse(window)
                if self.clip_enabled and self._clip_due(window, results):
                    clip = self._clip(window)
            except Exception as exc:  # a missing semantic result cannot be represented as analysed
                print(f"{self.name_}: V9 scene analysis failed: {exc}", flush=True)
            self._completed(window, clip, results)

    def _completed(self, window, clip=None, results=None):
        try:
            self.done.put_nowait((window, clip, results))
        except queue.Full:
            if window.frames:
                self.analysis_slot.release()
            # The camera process is already backlogged. Keep memory bounded while it catches up.

    @staticmethod
    def _clip_features(window, results):
        features = {}
        for zone, _, samples, action, _ in results:
            if window.reasons is None or window.reasons.get(zone) != "change" or not samples:
                continue
            mean = np.mean(np.stack([vec for _, vec in samples]), axis=0)
            norm = np.linalg.norm(mean)
            top = int(np.argmax(action)) if action is not None else None
            features[zone] = (mean / norm if norm else None, top, float(action[top]) if top is not None else 0.0)
        return features

    def _clip_due(self, window, results):
        current = self._clip_features(window, results)
        if not current:  # quiet and settled windows always carry a JPEG
            return False
        state = self.clip_state
        if window.starts or state is None or state[:2] != (window.plan, window.source_start):
            return True
        _, _, last_pts, references = state
        if window.start_pts - last_pts >= CLIP_MAX_GAP_S * 1e9:
            return True
        for zone, (vector, top, score) in current.items():
            if zone not in references:
                return True
            before, last_top, _ = references[zone]
            if vector is not None and before is not None and float(np.dot(vector, before)) < CLIP_SIM:
                return True
            if top is not None and score >= CLIP_ACTION and top != last_top:
                return True
        return False

    def _commit_clip(self, window, results):
        references = self._clip_features(window, results)
        state = self.clip_state
        if state is not None and state[:2] == (window.plan, window.source_start):
            references = {**state[3], **references}
        self.clip_state = window.plan, window.source_start, window.start_pts, references

    def _clip(self, window):
        if window.source_start != int(self.ring.h[H_SOURCE_START]):
            return None
        try:
            clip = request_clip(self.ring, window.start_pts, window.end_pts)
        except (OSError, ValueError) as exc:
            print(f"{self.name_}: V9 scene clip creation failed: {exc}", flush=True)
            return None
        if clip is None or window.source_start != int(self.ring.h[H_SOURCE_START]):
            return None
        body, start, end, width, height = clip
        if (body and start <= window.start_pts and end >= window.anchor_pts
                and end + CLIP_TAIL_ROUNDING_NS >= window.end_pts and width > 0 and height > 0):
            return clip
        return None

    def _analyse(self, window):
        results = []
        for zone, box in window.selected_scopes():
            frames = [(pts, captured, crop(frame, box)) for pts, captured, frame in window.frames]
            vectors = {}
            samples = []
            for i in sample_indices(len(frames), window.plan.sample_count):
                if i not in vectors:
                    vectors[i] = self.siglip.embed(np.ascontiguousarray(frames[i][2]))
                samples.append((frames[i][0], vectors[i]))
            action, action_pts = None, []
            if window.plan.action_enabled:
                try:
                    crops, action_pts = action_crops(frames)
                    logits = np.asarray(self.action([crops])["out"], dtype=np.float64).reshape(-1)
                    if logits.size != 174 or not np.isfinite(logits).all():
                        raise ValueError("VideoMAE must return 174 finite logits")
                    scores = np.exp(logits - logits.max())
                    action = scores / scores.sum()
                except Exception as exc:
                    print(f"{self.name_}: V9 scene action unavailable: {exc}", flush=True)
            results.append((zone, box, samples, action, action_pts))
        return results


# ---------------- package output (S5): one scene_sample per window, as contract sceneWindows (draft 2026-12-01) ----
ACTION_MODEL = ("MCG-NJU/videomae-small-finetuned-ssv2", "openvino-fp16-9070d80b1e56",
                f"scene-window-16f-{HEIGHT}h-short224-centercrop224-imagenet-v1")
ACTION_ZONE_PREP = f"scene-window-16f-{HEIGHT}h-zonebox-short224-centercrop224-imagenet-v1"
V9_SEMANTIC_PREP = "scene-window-224h-squash224-v1"
V9_ACTION_PREP = "scene-window-16f-224h-centercrop224-imagenet-v1"
V9_ZONE_ACTION_PREP = "scene-window-16f-224h-zonebox-short224-centercrop224-imagenet-v1"


def emit(worker, v8, utc, quiet_total=None):
    """Camera main loop: send every finished window (her V8 code is used from this thread only)."""
    if worker is None:
        return
    if isinstance(worker, V9Windows):
        worker.gate_seen(quiet_total)
        _emit_v9(worker, v8, utc)
        return
    worker.gate_seen(quiet_total)
    while True:
        try:
            window = worker.done.get_nowait()
        except queue.Empty:
            return
        try:
            sent = _emit_window(v8, window, utc)
            if sent:
                worker.stats["sent" if window.status == "analysed" else "sent_skipped"] += sent
                worker.commit_clip(window)  # S1
        except Exception as exc:  # noqa: BLE001
            worker.stats["send_errors"] += 1
            if worker.stats["send_errors"] <= 5:
                print(f"{time.strftime('%T')} {worker.name_}: scene window not sent: {type(exc).__name__}: {exc}", flush=True)


def _emit_v9(worker, pipeline, utc):
    if worker.available and worker.input[0] is not None:
        worker.pressure = not pipeline._scene_capacity(time.time())
    while True:
        try:
            window, clip, results = worker.done.get_nowait()
        except queue.Empty:
            return
        try:
            if worker.pressure:
                results = None
            if _emit_v9_window(pipeline, window, clip, results, utc):
                worker._commit_clip(window, results)
        except Exception as exc:
            print(f"{worker.name_}: V9 scene window handoff failed: {exc}", flush=True)
        finally:
            if window.frames:
                worker.analysis_slot.release()


def _emit_v9_window(pipeline, window, clip, results, utc):
    plan = window.plan
    start, end = (window.utc_seconds(p) for p in (window.start_pts, window.end_pts))
    now = time.time()
    end = min(end, max(now, window.anchor_utc_ns / 1e9))  # never before the last frame
    if clip is not None:
        _, first_pts, last_pts, _, _ = clip
        clip_start, clip_end = (window.utc_seconds(p) for p in (first_pts, last_pts))
        reported_end = end
        if window.anchor_pts <= last_pts and 0 < window.end_pts - last_pts <= CLIP_TAIL_ROUNDING_NS:
            reported_end = min(end, clip_end)
        # Keep actual media bounds and exact playback offsets. A reconnect burst can project the
        # clip tail into the future on this timeline, so use the in-window JPEG in that case.
        if clip_start <= start < reported_end <= clip_end <= now:
            end = reported_end
        else:
            clip = None
    mid_pts = window.frames[len(window.frames) // 2][0] if window.frames else window.anchor_pts
    fid = f"{pipeline.frame_base}:scene:{mid_pts}"
    scopes = results if results is not None else [(zone, box, (), None, ()) for zone, box in window.selected_scopes()]
    clip_owner = None
    clip_attempted = False
    for zone, box, samples, action, action_pts in scopes:
        status = "analysed" if samples else "skipped_pressure"
        info = {"window_id": window.window_id, "started_at": utc(start), "ended_at": utc(end),
                "status": status, "frame_count": window.frame_count}
        event = pipeline._event("scene_sample", end, fid, plan.use_case_id, trigger="window",
                                scope="full_frame" if zone is None else "geometry",
                                zone_id=zone, window=info, evidence_ids=[], embedding_ids=[])
        event.update(schema_version="9.0", config_revision=plan.revision, stream_session_id=plan.session_id)
        if not samples:
            _persist_v9_skip(pipeline, event)
            continue
        info["motion_fraction"] = change_fraction(window.frames, box, V9_FPS)
        changed = window.reasons is None or window.reasons.get(zone) == "change"
        carries_clip = clip is not None and changed and not clip_attempted
        if carries_clip:
            clip_attempted = True
            body, _, _, width, height = clip
            clip_started_at = utc(clip_start)
            metadata = {
                "schema_version": event["schema_version"],
                "evidence_id": str(uuid.uuid4()), "observation_id": event["observation_id"],
                "evidence_type": "clip", "captured_at": clip_started_at,
                "source_frame_id": fid, "source_bbox_normalized": None, "content_type": "video/mp4",
                "width": width, "height": height, "size_bytes": len(body),
                "sha256": "sha256:" + hashlib.sha256(body).hexdigest(),
                "clip_started_at": clip_started_at, "clip_ended_at": utc(clip_end),
            }
            info["clip_observation_id"] = event["observation_id"]
        else:
            frame = window.frames[len(window.frames) // 2][2]
            image = np.ascontiguousarray(crop(frame, box))
            if box is None:
                bounds = None
            else:
                height, width = frame.shape[:2]
                x = int(box[0] * width)
                y = int(box[1] * height)
                bounds = (x, y, x + image.shape[1], y + image.shape[0])
            metadata, body = pipeline._evidence(
                event, fid, image, "frame" if zone is None else "scene_region_crop", bounds,
                frame.shape, window.utc_seconds(mid_pts),
            )
            metadata["schema_version"] = event["schema_version"]
            if changed and clip_owner is not None:
                info["clip_observation_id"] = clip_owner
        embeddings = []
        for pts, vector in samples:
            embedding = pipeline._embedding(event, metadata, fid, vector, "siglip2-base-v1", "semantic",
                                            window.utc_seconds(pts), None)
            embedding.update(schema_version=event["schema_version"], preprocessing_id=V9_SEMANTIC_PREP)
            embeddings.append(embedding)
        if action is not None:
            model_id, version, _ = ACTION_MODEL
            event["action"] = {"profile_id": "videomae-small-ssv2-v1", "model_id": model_id, "model_version": version,
                               "preprocessing_id": V9_ACTION_PREP if zone is None else V9_ZONE_ACTION_PREP,
                               "scores": action.tolist(), "frames_started_at": utc(window.utc_seconds(action_pts[0])),
                               "frames_ended_at": utc(window.utc_seconds(action_pts[-1])), "frame_count": len(action_pts)}
        event["evidence_ids"] = [metadata["evidence_id"]]
        event["embedding_ids"] = [embedding["embedding_id"] for embedding in embeddings]
        if pipeline._persist(event, [(metadata, body)], embeddings) is False:
            skipped = dict(event, window=dict(info, status="skipped_pressure"), evidence_ids=[], embedding_ids=[])
            skipped["window"].pop("clip_observation_id", None)
            skipped["window"].pop("motion_fraction", None)
            skipped.pop("action", None)
            _persist_v9_skip(pipeline, skipped)
        elif carries_clip:
            clip_owner = event["observation_id"]
    return clip_owner is not None


def _persist_v9_skip(pipeline, event):
    if pipeline._persist(event) is False:
        print(f"{event['camera_id']}: V9 scene skip rejected for window {event['window']['window_id']}", flush=True)


def configure_worker(worker, name, paths, pipeline):
    plan = v9_plan(pipeline)
    if worker is None:
        if plan is None:
            return None
        if "scene_shm" not in paths or "scene_server" not in paths:
            raise RuntimeError("V9 scene_windows binding requires the scene ring and shared model server")
        worker = V9Windows(name, paths)
        worker.set_plan(plan)
        worker.start()
    elif worker.available and plan != worker.input[0]:
        worker.set_plan(plan)
    return worker


def scene_search_model(pipeline, model):
    return model if has_scene_search(pipeline.bindings) else None


def stream_status(worker, pipeline, state):
    if isinstance(worker, V9Windows):
        available = state == "healthy"
        if available != worker.available:
            worker.available = available
            worker.set_plan(v9_plan(pipeline) if available else None)


def _emit_window(v8, w, utc):
    bindings = [b for b in v8.bindings if b["app"] == "scene_search"]
    if not bindings:
        return 0
    frame_s = 1.0 / FPS
    # 2026-12-17: ONE rule for every time of the window (edges, picture, vectors, action frames): stream time, anchored
    # at the arrival of the window's LAST frame. Before, the edges were anchored at the FIRST frame while the frames kept
    # their own arrival times: after a (re)connect, buffered video arrives in a burst, so the frames were squeezed into
    # ~0.6 s and the window end landed up to 2 s in the future. Never later than now.
    p1, r1 = w.frames[-1][0], w.frames[-1][1] / 1e9
    real = lambda pts: r1 - (p1 - pts) / 1e9  # noqa: E731  stream time -> wall clock (same camera timeline)
    times = {pts: real(pts) for pts, _, _ in w.frames}
    t_start, t_end = real(w.start_pts), min(real(w.end_pts), max(time.time(), r1))  # never before its last frame
    fid = lambda pts: f"{v8.frame_base}:scene:{pts // 1000000}"  # noqa: E731  stream time in ms (F26: bounded id)
    mid_pts, _, mid_frame = w.frames[len(w.frames) // 2]
    sent = 0
    targets = [(b, z) for b in bindings for z in (b.get("geometry_ids") or [] if b["scope"] == "geometry" else [None])]
    targets.sort(key=lambda t: t[1] is not None)  # full frame first: it carries the window's clip when there is one
    carrier = None  # user request 2026-12-02: ONE clip upload per window; the window's other events point at it
    for b, zone in targets:
        if zone not in w.todo:
            continue  # 2026-12-07: this scope's picture did not change in the window (not analysed, nothing to send)
        if zone is None:
            siglip, action, action_pts, box = w.siglip, w.action, w.action_pts, None
        elif zone in w.zones:
            r = w.zones[zone]
            siglip, action, action_pts, box = r["siglip"], r["action"], r["action_pts"], r["box"]
        elif w.status == "analysed":
            continue  # zone added after this window was analysed: from the next window on
        else:
            siglip, action, action_pts, box = [], None, [], None
        window = {"window_id": w.window_id, "started_at": utc(t_start), "ended_at": utc(t_end), "status": w.status,
                  "frame_count": int(round((w.end_pts - w.start_pts) / 1e9 * FPS)) if w.status != "analysed" else len(w.frames)}
        event = v8._event("scene_sample", t_end, fid(mid_pts), b["use_case_id"], trigger="window", scope=b["scope"],
                          zone_id=zone, window=window, evidence_ids=[], embedding_ids=[])
        if w.status != "analysed":
            v8._persist(event)
            sent += 1
            continue
        # user decision 2026-12-01: a window with a clip sends the clip (no extra picture). Without a clip - not due under
        # the clip rules (2026-12-07), or it could not be made (no keyframe yet after a reconnect) - one frame of the
        # window is sent instead so the vectors still have their evidence
        if w.clip is not None and carrier is None:
            import hashlib
            body, cs, ce, cw, ch = w.clip
            clip_meta = {"schema_version": "7.0", "evidence_id": str(uuid.uuid4()), "observation_id": event["observation_id"],
                         "evidence_type": "clip", "captured_at": utc(real(cs)), "source_frame_id": fid(mid_pts),
                         "source_bbox_normalized": None, "content_type": "video/mp4", "width": max(1, cw),
                         "height": max(1, ch), "size_bytes": len(body),
                         "sha256": "sha256:" + hashlib.sha256(body).hexdigest(),
                         "clip_started_at": utc(real(cs)), "clip_ended_at": utc(real(ce))}  # real times, never stretched
            evidence = [(clip_meta, body)]
        elif box is None:
            evidence = [v8._evidence(event, fid(mid_pts), mid_frame, "frame", None, mid_frame.shape, times[mid_pts])]
        else:  # zone: the zone's crop of the middle frame (as her V8 zone samples); the clip is with the carrier event
            hh, ww = mid_frame.shape[:2]
            bounds = (int(box[0] * ww), int(box[1] * hh), int(round(box[2] * ww)), int(round(box[3] * hh)))
            evidence = [v8._evidence(event, fid(mid_pts), np.ascontiguousarray(crop(mid_frame, box)), "scene_region_crop",
                                     bounds, mid_frame.shape, times[mid_pts])]
        # every child carries the window event's source_frame_id (agent association rule); its own frame is its captured_at;
        # the vectors point into the clip (their frames are in it), or to the fallback frame
        embeddings = [v8._embedding(event, evidence[0][0], fid(mid_pts), vector, "siglip2-base-v1", "semantic", times[pts], None)
                      for pts, vector in siglip]
        if action is not None:  # in the event itself (contract: not an embedding; the agent wants L2-normalized ones)
            a_times = [times[p] for p in action_pts]
            model_id, version, prep = ACTION_MODEL
            event["action"] = {"profile_id": "videomae-small-ssv2-v1", "model_id": model_id, "model_version": version,
                               "preprocessing_id": prep if box is None else ACTION_ZONE_PREP,
                               "scores": [min(1.0, max(0.0, float(v))) for v in action],  # ALL label scores, label order
                               "frames_started_at": utc(min(a_times)), "frames_ended_at": utc(max(a_times)),
                               "frame_count": len(action_pts)}
        if not embeddings:
            continue  # contract: an analysed window carries its vectors
        if w.clip is not None:  # every event of a window with a clip names the event carrying it (the carrier: itself)
            carrier = carrier or event["observation_id"]
            event["window"]["clip_observation_id"] = carrier
        event["evidence_ids"] = [m[0]["evidence_id"] for m in evidence]
        event["embedding_ids"] = [e["embedding_id"] for e in embeddings]
        v8._persist(event, evidence, embeddings)
        sent += 1
    return sent


def reconfigure(worker, name, paths, bindings, zones=None):
    """New desired-state revision, applied live (no restart): start the windows if scene_search was added, stop them
    if it was removed, else take the new interval. Returns the camera's worker (or None)."""
    if not ENABLED or "scene_shm" not in paths:
        return worker
    if not has_scene_search(bindings):
        if worker is not None:
            worker.stop()
            print(f"{time.strftime('%T')} {name}: scene windows stopped (scene_search removed)", flush=True)
        return None
    if worker is None:
        return start_worker(name, paths, bindings, zones)
    new = settings(bindings, zones)
    if any(new[k] != worker.conf.get(k) for k in ("interval_s", "scopes", "quiet_s")):
        old = worker.conf.get("scopes") or {}
        worker.reset_scopes({z for z in set(old) | set(new["scopes"]) if old.get(z) != new["scopes"].get(z)})  # S5
        worker.conf = new
        print(f"{time.strftime('%T')} {name}: scene windows: a window every {new['interval_s']:g} s ({new['from']}), "
              f"on {_scope_text(new)}; {_trigger_text(new)}", flush=True)
    return worker


def _scope_text(conf):
    return ", ".join("full frame" if z is None else f"zone {z} box {tuple(round(v, 2) for v in b)}"
                     for z, b in conf["scopes"].items()) or "nothing"


def start_worker(name, paths, bindings, zones=None):
    if not ENABLED or "scene_shm" not in paths:
        return None
    if not has_scene_search(bindings):
        print(f"{time.strftime('%T')} {name}: scene windows not started: no scene_search use case", flush=True)
        return None
    conf = settings(bindings, zones)
    w = Windows(name, paths, conf)
    w.start()
    print(f"{time.strftime('%T')} {name}: scene windows on ({conf['from']}): {conf['window_s']:g} s windows, {FPS} frames/s "
          f"kept (height {HEIGHT}), SigLIP2 on {conf['siglip_n']} frame(s) per window, VideoMAE {'on' if conf['action'] else 'off'}, "
          f"clip {'on' if conf['clip'] else 'off'}, a window every {conf['interval_s']:g} s, on {_scope_text(conf)}; "
          f"{_trigger_text(conf)}; her interval/trigger scene samples off", flush=True)
    return w


def _trigger_text(conf):
    check = (f"a scope only when its picture changed (>= {CHANGE_AREA:g} of it)" if CHANGE else "every scope (SCENE_CHANGE=0)")
    clips = ("clips: activity start / scene or action changed since the last clip / "
             f"{CLIP_MAX_GAP_S:g} s without" if CLIP_RULE != "every" else "clips: every window")
    if not conf.get("quiet_s"):
        return f"every window, {check} (SCENE_QUIET_S=0); {clips}"
    return (f"windows while the motion gate is OFF (motion): {check}; one per scope every {conf['quiet_s']:g} s "
            f"otherwise; {clips}")
