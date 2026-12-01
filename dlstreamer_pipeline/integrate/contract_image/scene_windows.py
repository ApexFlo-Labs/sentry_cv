"""Scene windows (user decisions 2026-12-01): a small-frame ring per camera and fixed time windows built from it.

Design (agreed with the user, see ~/Documents/scene-branch-2026-12-01):
  engine:   camera tee (before the motion gate, like the fire branch) -> videorate <= SCENE_FPS -> vapostproc (GPU) ->
            BGRx, height 224, camera aspect -> C probe (cscene.c) -> this camera's small-frame ring (shared memory).
            No frame is held on the GPU; no 1080p copy.
  camera event process: a thread follows the ring, keeps copies of the newest frames and closes one SceneWindow every
            SCENE_WINDOW_S seconds of stream time (by frame timestamps). A SceneWindow OWNS its frames (copied out of the
            ring), so every model and the clip use exactly the same frames, however late they run.
  models:   SigLIP2 on SCENE_SIGLIP_N frames of the window, evenly spread (shared model server, NPU, same preprocessing
            as today: her OpenVINOSceneExtractor). VideoMAE and the clip are later steps (S3, S4).
  pressure: one window waits at most; if the models are still busy when the next window closes, that window is counted
            as skipped (never silently dropped).
SCENE_WINDOWS=1 turns it on (default off = image unchanged); then her interval/trigger scene samples are off in the
event process (the windows replace them). Package output of windows is a later step (S5); until then results are
counted and logged only.
"""
import os
import threading
import time
import uuid
from collections import deque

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
CLIP = ENABLED and os.getenv("SCENE_CLIP") == "1"      # the window's clip (S4, not built yet)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255  # VideoMAE preprocessor_config.json (ImageNet)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255
HEIGHT = 224
MAX_W = 528                                            # up to 21:9 at height 224
SLOTS = int(os.getenv("SCENE_SLOTS") or 16)            # ring slack for the reader thread (~3 s at 5 fps)
SLOT_BYTES = MAX_W * HEIGHT * 4
HDR = 1024


def ring_bytes():
    return HDR + SLOTS * (64 + SLOT_BYTES)


# ---------------- engine side (integrate9.py, patched by scene_patch.py) ----------------
def has_scene_search(bindings):
    """Windows run only for a camera whose desired state has a full-frame scene_search use case (contract sceneWindows)."""
    return any(b.get("app") == "scene_search" and b.get("scope") == "full_frame" for b in bindings or [])


def wants(cam):
    """Engine side: does this camera get the scene tap? Every camera when SCENE_WINDOWS=1, so the scene_search use
    case can be switched on and off live: usecase_gates.py drops the tap's frames at its head while the use case is off
    (no GPU scaling, no copies). The camera's window thread only runs where the use case is on (start_worker)."""
    return ENABLED


def source_tap(cam):
    """Extra branch of the camera source bin (after its tee t, before the motion gate); empty if not wanted."""
    if not wants(cam):
        return ""
    return (f" t. ! queue name=sceneq leaky=downstream max-size-buffers=2 ! videorate drop-only=true skip-to-first=true max-rate={FPS} "
            f"! vapostproc ! video/x-raw,format=BGRx,height={HEIGHT},pixel-aspect-ratio=1/1 "  # square pixels: width follows the
            f"! queue name=scenetail leaky=downstream max-size-buffers=2")  # camera aspect (1080p -> 398x224; without it 1920x224)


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
    shm = shared_memory.SharedMemory(create=True, size=ring_bytes())
    np.ndarray((HDR // 8,), dtype=np.int64, buffer=shm.buf)[:] = 0
    ring = cg.cscene_new(ctypes.addressof(ctypes.c_char.from_buffer(shm.buf)), SLOTS, SLOT_BYTES)
    pad = pipeline.get_by_name(f"ssink{n}").get_static_pad("sink")
    cg.cscene_attach(ctypes.c_void_p(ring), ctypes.c_void_p(hash(pad)))
    return shm, ring


def link_source(Gst, pipeline, cam, cg, drop_eos, log):
    """After the camera source bin is added: ghost pad 'scene' -> sin<n>, size read again (camera may have changed)."""
    import ctypes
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


def worker_paths(cam, requests, responses):
    """Extra entries for the camera's event process: its ring and its own model-server response queue."""
    if not ENABLED:
        return {}
    return {"scene_shm": cam["scene_shm"].name, "scene_server": (requests, responses[cam["name"] + "#scene"]),
            "scene_action_dir": ACTION_DIR}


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
    return {c["name"] + "#scene": ctx.Queue() for c in cams} if ENABLED else {}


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
                 "action", "action_pts", "status")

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


def pick(n, k):
    """k indices spread evenly over n frames (first .. last)."""
    if k <= 0 or n == 0:
        return []
    if k == 1:
        return [n // 2]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def settings(bindings):
    """User decision 2026-12-01: the desired state only gives scene_search's (optional) sample_interval_seconds = how
    often a window starts; absent or shorter than a window -> back-to-back windows. Everything else is the CV's
    (image settings): window length, SigLIP2 vectors per window, action scores, clip."""
    b = next((b for b in bindings or [] if b.get("app") == "scene_search" and b.get("scope") == "full_frame"), None) or {}
    interval = b.get("sample_interval_seconds")
    return {"window_s": WINDOW_S, "siglip_n": SIGLIP_N, "action": ACTION, "clip": CLIP,
            "interval_s": max(WINDOW_S, float(interval)) if interval else WINDOW_S,
            "from": f"interval {interval:g} s from desired state" if interval else "no interval: back-to-back"}


class Windows(threading.Thread):
    def __init__(self, name, paths, conf=None):
        super().__init__(name=f"scene-{name}", daemon=True)
        self.name_ = name
        self.conf = conf or settings([])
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
                      "ms_window": 0.0, "action": 0, "ms_action": 0.0, "sent": 0, "sent_skipped": 0, "send_errors": 0}
        import queue
        self.done = queue.Queue(maxsize=64)  # finished windows -> the camera's main loop (the only thread using her V8 code)
        self.last_top = ""
        self.models = threading.Thread(target=self._models, name=f"scene-models-{name}", daemon=True)

    def run(self):
        self.models.start()
        last_log = time.time()
        while True:
            for pts, t_real, frame in self.ring.read_new():
                if self.frames and pts < self.frames[-1][0]:  # camera source rebuilt: timestamps restart
                    self.frames.clear()
                    self.win_start = None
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
                      f"{s['skipped_busy']}, gaps {s['gaps']}), frames/window {s['frames'] / max(s['windows'], 1):.1f}, "
                      f"SigLIP2 {s['siglip']} ({s['ms_siglip'] / max(s['siglip'], 1):.0f} ms each), VideoMAE {s['action']} "
                      f"({s['ms_action'] / max(s['action'], 1):.0f} ms each, last top: {self.last_top}), window done in "
                      f"{s['ms_window'] / n:.0f} ms, ring missed {self.ring.missed} | sent {s['sent']} "
                      f"(skipped reported {s['sent_skipped']}, errors {s['send_errors']})", flush=True)
            time.sleep(0.05)

    def _close_windows(self, newest_pts):
        span = int(self.conf["window_s"] * 1e9)
        while newest_pts >= self.win_start + span:
            end = self.win_start + span
            frames = [f for f in self.frames if self.win_start <= f[0] < end]
            if frames:
                window = SceneWindow(self.name_, frames, self.win_start, end)
                self.stats["windows"] += 1
                self.stats["frames"] += len(frames)
                with self.cv:
                    if self.pending is not None:  # models still busy with the previous window: this one is skipped
                        self.stats["skipped_busy"] += 1
                        window.status = "skipped_pressure"
                        window.frames = window.frames[len(window.frames) // 2:len(window.frames) // 2 + 1]  # keep times only
                        self._hand_over(window)
                    else:
                        self.pending = window
                        self.cv.notify()
            else:
                self.stats["gaps"] += 1
            self.win_start += int(self.conf["interval_s"] * 1e9)  # next window: management's interval (>= window length)
            if newest_pts - self.win_start > 2 * span:  # long gap in the stream: restart at the newest frame
                self.win_start = newest_pts

    def _models(self):
        while True:
            with self.cv:
                while self.pending is None:
                    self.cv.wait()
                window = self.pending
            t0 = time.perf_counter()
            try:
                if self.siglip is not None:
                    for i in pick(len(window.frames), self.conf["siglip_n"]):
                        pts, _, frame = window.frames[i]
                        t = time.perf_counter()
                        window.siglip.append((pts, self.siglip.embed(frame)))
                        self.stats["ms_siglip"] += (time.perf_counter() - t) * 1000
                        self.stats["siglip"] += 1
                if self.action is not None and len(window.frames) >= 2:
                    t = time.perf_counter()
                    crops, window.action_pts = action_crops(window.frames)
                    logits = np.asarray(self.action([crops])["out"], dtype=np.float32).reshape(-1)
                    p = np.exp(logits - logits.max())
                    window.action = p / p.sum()  # ALL scores are kept (user: the edge decides nothing)
                    self.stats["ms_action"] += (time.perf_counter() - t) * 1000
                    self.stats["action"] += 1
                    top = int(window.action.argmax())
                    self.last_top = f"{self.labels[top] if top < len(self.labels) else top} {window.action[top]:.2f}"
                self.stats["analysed"] += 1
            except Exception as exc:  # noqa: BLE001
                print(f"{time.strftime('%T')} {self.name_}: scene window error: {type(exc).__name__}: {exc}", flush=True)
                window.status = "skipped_pressure"  # not analysed: reported as such, never as an empty result
            self.stats["ms_window"] += (time.perf_counter() - t0) * 1000
            self._hand_over(window)
            with self.cv:
                self.pending = None

    def _hand_over(self, window):
        try:
            self.done.put_nowait(window)
        except Exception:  # main loop far behind: count it (the window is lost, not silently)
            self.stats["send_errors"] += 1


# ---------------- package output (S5): one scene_sample per window, as contract sceneWindows (draft 2026-12-01) ----
ACTION_MODEL = ("MCG-NJU/videomae-small-finetuned-ssv2", "openvino-fp16-9070d80b1e56",
                "scene-window-16f-224h-centercrop224-imagenet-v1")


def emit(worker, v8, utc):
    """Camera main loop: send every finished window (her V8 code is used from this thread only)."""
    if worker is None:
        return
    while True:
        try:
            window = worker.done.get_nowait()
        except Exception:
            return
        try:
            sent = _emit_window(v8, window, utc)
            if sent:
                worker.stats["sent" if window.status == "analysed" else "sent_skipped"] += sent
        except Exception as exc:  # noqa: BLE001
            worker.stats["send_errors"] += 1
            if worker.stats["send_errors"] <= 5:
                print(f"{time.strftime('%T')} {worker.name_}: scene window not sent: {type(exc).__name__}: {exc}", flush=True)


def _emit_window(v8, w, utc):
    bindings = [b for b in v8.bindings if b["app"] == "scene_search" and b["scope"] == "full_frame"]
    if not bindings:
        return 0
    frame_s = 1.0 / FPS
    times = {pts: t_real / 1e9 for pts, t_real, _ in w.frames}
    t_start = w.start_real / 1e9
    t_end = max(w.end_real / 1e9 + frame_s, t_start + frame_s)
    fid = lambda pts: f"{v8.camera_id}:scene:{pts // 1000000}"  # noqa: E731  stream time in ms
    mid_pts, _, mid_frame = w.frames[len(w.frames) // 2]
    sent = 0
    for b in bindings:
        window = {"window_id": w.window_id, "started_at": utc(t_start), "ended_at": utc(t_end), "status": w.status,
                  "frame_count": int(round((w.end_pts - w.start_pts) / 1e9 * FPS)) if w.status != "analysed" else len(w.frames)}
        event = v8._event("scene_sample", t_end, fid(mid_pts), b["use_case_id"], trigger="window", scope="full_frame",
                          zone_id=None, window=window, evidence_ids=[], embedding_ids=[])
        if w.status != "analysed":
            v8._persist(event)
            sent += 1
            continue
        media = v8._evidence(event, fid(mid_pts), mid_frame, "frame", None, mid_frame.shape, times[mid_pts])
        # every child carries the window event's source_frame_id (agent association rule); its own frame is its captured_at
        embeddings = [v8._embedding(event, media[0], fid(mid_pts), vector, "siglip2-base-v1", "semantic", times[pts], None)
                      for pts, vector in w.siglip]
        if w.action is not None:  # in the event itself (contract: not an embedding; the agent wants L2-normalized ones)
            a_times = [times[p] for p in w.action_pts]
            model_id, version, prep = ACTION_MODEL
            event["action"] = {"profile_id": "videomae-small-ssv2-v1", "model_id": model_id, "model_version": version,
                               "preprocessing_id": prep,
                               "scores": [min(1.0, max(0.0, float(v))) for v in w.action],  # ALL label scores, label order
                               "frames_started_at": utc(min(a_times)), "frames_ended_at": utc(max(a_times)),
                               "frame_count": len(w.action_pts)}
        if not embeddings:
            continue  # contract: an analysed window carries its vectors
        event["evidence_ids"] = [media[0]["evidence_id"]]
        event["embedding_ids"] = [e["embedding_id"] for e in embeddings]
        v8._persist(event, [media], embeddings)
        sent += 1
    return sent


def start_worker(name, paths, bindings):
    if not ENABLED or "scene_shm" not in paths:
        return None
    if not has_scene_search(bindings):
        print(f"{time.strftime('%T')} {name}: scene windows not started: no full-frame scene_search use case", flush=True)
        return None
    conf = settings(bindings)
    w = Windows(name, paths, conf)
    w.start()
    print(f"{time.strftime('%T')} {name}: scene windows on ({conf['from']}): {conf['window_s']:g} s windows, {FPS} frames/s "
          f"kept (height {HEIGHT}), SigLIP2 on {conf['siglip_n']} frame(s) per window, VideoMAE {'on' if conf['action'] else 'off'}, "
          f"clip {'requested (not built yet)' if conf['clip'] else 'off'}, a window every {conf['interval_s']:g} s; "
          f"her interval/trigger scene samples off", flush=True)
    return w
