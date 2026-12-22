"""Enrollment session process (one camera, one session); started and stopped by the supervisor.

python3 -m enrollment --camera-id ID --source file:/run/secrets/... --session-id UUID --expires-at ISO
    --deployment-id ID --config-revision N --fps 8 --status-file PATH [--scrfd P --whenet P --adaface P]

Own GPU decode (GStreamer), own models (GPU/NPU only), live lane and package over the delivery agent socket
(SENTINEL_DELIVERY_AGENT_SOCKET). Exit codes: 0 done, 3 cancelled, 4 expired, 5 idle_timeout, 1 failed.
The camera URL is never logged.
"""
import argparse
import ctypes
import ctypes.util
import datetime
import importlib.util
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from enrollment.loop import EXIT, idle_seconds, make_submit, run_session, write_status  # noqa: F401 (re-exported)

PIPELINE = ("{source} ! vapostproc name=srcpp ! video/x-raw,format=BGRx ! videorate ! "
            "video/x-raw,framerate={fps}/1 ! appsink name=sink max-buffers=2 drop=true")
PULL_TIMEOUT = 0.5
RECONNECT_SECONDS = 2.0


def read_source(source):
    """`file:/path` secret holding the camera URL (as adapter._camera_to_worker)."""
    return Path(source.removeprefix("file:")).read_text(encoding="utf-8").strip()


class _MapInfo(ctypes.Structure):
    """GstMapInfo (gst/gstmemory.h)."""
    _fields_ = [("memory", ctypes.c_void_p), ("flags", ctypes.c_int), ("data", ctypes.POINTER(ctypes.c_uint8)),
                ("size", ctypes.c_size_t), ("maxsize", ctypes.c_size_t), ("user_data", ctypes.c_void_p * 4),
                ("_gst_reserved", ctypes.c_void_p * 4)]


_GST = None


def _libgst():
    global _GST
    if _GST is None:
        lib = ctypes.CDLL(ctypes.util.find_library("gstreamer-1.0") or "libgstreamer-1.0.so.0")
        lib.gst_buffer_map.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MapInfo), ctypes.c_int]
        lib.gst_buffer_map.restype = ctypes.c_int
        lib.gst_buffer_unmap.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MapInfo)]
        lib.gst_buffer_unmap.restype = None
        _GST = lib
    return _GST


def _sample_to_bgr(sample):
    """BGRx sample -> BGR array with one pass over the mapped frame: gst_buffer_map through ctypes gives a
    zero-copy strided view (PyGObject's MapInfo.data would copy the 8 MB frame into bytes first), and
    cv2.cvtColor reads it once into the new array. The mapped memory is the VA surface (uncached), so this read
    is the floor of the cost."""
    s = sample.get_caps().get_structure(0)
    w, h = s.get_value("width"), s.get_value("height")
    buf = sample.get_buffer()
    lib, info, ptr = _libgst(), _MapInfo(), hash(buf)  # hash() of a PyGObject boxed value is its C pointer
    if not lib.gst_buffer_map(ptr, ctypes.byref(info), 1):   # GST_MAP_READ
        raise RuntimeError("cannot map frame buffer")
    try:
        from gi.repository import GstVideo
        meta = GstVideo.buffer_get_video_meta(buf)
        stride, offset = (meta.stride[0], meta.offset[0]) if meta else (info.size // h, 0)
        if offset + stride * h > info.size or stride < w * 4:
            raise RuntimeError("unexpected frame layout")
        flat = np.ctypeslib.as_array(info.data, shape=(info.size,))
        view = flat[offset:offset + stride * h].reshape(h, stride)[:, :w * 4].reshape(h, w, 4)
        bgr = cv2.cvtColor(view, cv2.COLOR_BGRA2BGR)
    finally:
        lib.gst_buffer_unmap(ptr, ctypes.byref(info))
    return bgr, buf.pts


def _live_gst_paths():
    here = Path(__file__).resolve().parents[1]
    root = os.environ.get("DLS_INTEGRATE_ROOT")
    if root:
        integrate = Path(root) / "integrate"
        return integrate / "contract_glue.py", integrate / "gatesc" / "cgates.so"
    return here / "contract_glue.py", here.parent / "gatesc" / "cgates.so"


def _load_source_setup(path):
    # The image puts this module beside the live engine, outside the supervisor's PYTHONPATH.
    spec = importlib.util.spec_from_file_location("contract_glue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.camera_source_setup


def gst_frames(uri, fps):
    """(bgr, pts) at `fps`, or None when no frame arrived within PULL_TIMEOUT. On EOS / error the stream is reopened
    after RECONNECT_SECONDS (the loop ends the session when frames stay away longer than the idle timeout)."""
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstVideo", "1.0")
    from gi.repository import Gst
    Gst.init([])
    address = urlsplit(uri)
    is_tcp = address.scheme == "tcp"
    source = ("tcpclientsrc name=src timeout=30 ! tsdemux ! decodebin3"
              if is_tcp else "uridecodebin name=src")
    glue_path, gates_path = _live_gst_paths()
    source_setup = None if is_tcp else _load_source_setup(glue_path)
    gates = ctypes.CDLL(str(gates_path))
    attach_stamp = gates.cstamp_attach
    attach_stamp.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    attach_stamp.restype = None
    # cstamp_attach makes missing-PTS buffers writable and counts repairs in header[101].
    # Keep the counter storage alive through all pipeline teardowns.
    stamp_counters = (ctypes.c_int64 * 102)()
    while True:
        pipe = Gst.parse_launch(PIPELINE.format(source=source, fps=int(fps)))
        src = pipe.get_by_name("src")
        if is_tcp:
            src.set_property("host", address.hostname)
            src.set_property("port", address.port)
        else:
            src.connect("source-setup", source_setup)
            src.set_property("uri", uri)
        sink, bus = pipe.get_by_name("sink"), pipe.get_bus()
        stamp_pad = pipe.get_by_name("srcpp").get_static_pad("src")
        attach_stamp(hash(stamp_pad), stamp_counters)
        try:
            pipe.set_state(Gst.State.PLAYING)
            while True:
                sample = sink.emit("try-pull-sample", int(PULL_TIMEOUT * Gst.SECOND))
                if sample is None:
                    msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                    if msg is not None or sink.get_property("eos"):
                        kind = "error" if msg is not None and msg.type == Gst.MessageType.ERROR else "eos"
                        print(f'{{"event": "enrollment_stream_{kind}"}}', file=sys.stderr, flush=True)
                        break
                    yield None
                    continue
                yield _sample_to_bgr(sample)
        finally:
            pipe.set_state(Gst.State.NULL)
        until = time.monotonic() + RECONNECT_SECONDS
        while time.monotonic() < until:
            time.sleep(PULL_TIMEOUT)
            yield None


def _epoch(iso):
    return datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m enrollment")
    p.add_argument("--camera-id", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--session-id", required=True)
    p.add_argument("--expires-at", required=True)
    p.add_argument("--deployment-id", required=True)
    p.add_argument("--config-revision", type=int, required=True)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--status-file", required=True)
    p.add_argument("--scrfd", default=os.environ.get("ENROLL_SCRFD_PATH"))
    p.add_argument("--whenet", default=os.environ.get("ENROLL_WHENET_PATH"))
    p.add_argument("--adaface", default=os.environ.get("ENROLL_ADAFACE_PATH"))
    a = p.parse_args(argv)
    for k in ("scrfd", "whenet", "adaface"):
        if not getattr(a, k):
            p.error(f"--{k} or ENROLL_{k.upper()}_PATH is required")
    return a


def main(argv=None):
    from enrollment.live import socket_path
    from enrollment.ws_live import LiveLane
    from enrollment.session import Session
    from enrollment.slots import Gates, SlotBoard

    a = parse_args(argv)
    cv2.setNumThreads(1)   # OpenCV's worker pool spins on the uncached frame reads; one thread costs less CPU
    clock, wallclock = time.monotonic, time.time
    expires_at = clock() + (_epoch(a.expires_at) - wallclock())
    session = Session(a.session_id, a.camera_id, expires_at, idle_seconds(), SlotBoard(Gates.from_env()), (0, 0),
                      clock=clock)
    sock = socket_path()
    lane = LiveLane(sock, a.session_id, wait=2)
    try:
        from enrollment.faces import EnrollmentModels
        models = EnrollmentModels(a.scrfd, a.whenet, a.adaface)
        frames = gst_frames(read_source(a.source), a.fps)
    except Exception as exc:  # noqa: BLE001 - report failed, never the URL
        print(f'{{"event": "enrollment_start_failed", "error": "{type(exc).__name__}"}}', file=sys.stderr, flush=True)
        session.mark_failed("start_failed")
        write_status(a.status_file, session, wallclock)
        return EXIT["failed"]
    submit_fn = make_submit(session, a.camera_id, a.deployment_id, a.config_revision)
    return run_session(frames, models, lane, session, submit_fn, clock, wallclock, status_file=a.status_file)


if __name__ == "__main__":
    sys.exit(main())
