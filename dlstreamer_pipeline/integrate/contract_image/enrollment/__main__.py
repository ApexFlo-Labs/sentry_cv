"""Enrollment session process (one camera, one session); started and stopped by the supervisor.

python3 -m enrollment --camera-id ID --source file:/run/secrets/... --session-id UUID --expires-at ISO
    --deployment-id ID --config-revision N --fps 8 --status-file PATH [--scrfd P --whenet P --adaface P]

Own GPU decode (GStreamer), own models (GPU/NPU only), live lane and package over the delivery agent socket
(SENTINEL_DELIVERY_AGENT_SOCKET). Exit codes: 0 done, 3 cancelled, 4 expired, 5 idle_timeout, 1 failed.
The camera URL is never logged.
"""
import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np

from enrollment.loop import EXIT, idle_seconds, make_submit, run_session, write_status  # noqa: F401 (re-exported)

PIPELINE = ("uridecodebin name=src ! vapostproc ! video/x-raw,format=BGRx ! videorate ! "
            "video/x-raw,framerate={fps}/1 ! appsink name=sink max-buffers=2 drop=true")
PULL_TIMEOUT = 0.5
RECONNECT_SECONDS = 2.0


def read_source(source):
    """`file:/path` secret holding the camera URL (as adapter._camera_to_worker)."""
    return Path(source.removeprefix("file:")).read_text(encoding="utf-8").strip()


def _sample_to_bgr(sample):
    from gi.repository import Gst
    s = sample.get_caps().get_structure(0)
    w, h = s.get_value("width"), s.get_value("height")
    buf = sample.get_buffer()
    ok, info = buf.map(Gst.MapFlags.READ)
    if not ok:
        raise RuntimeError("cannot map frame buffer")
    try:
        stride = info.size // h
        a = np.frombuffer(info.data, np.uint8, count=stride * h).reshape(h, stride)
        bgr = a[:, :w * 4].reshape(h, w, 4)[:, :, :3].copy()
    finally:
        buf.unmap(info)
    return bgr, buf.pts


def gst_frames(uri, fps):
    """(bgr, pts) at `fps`, or None when no frame arrived within PULL_TIMEOUT. On EOS / error the stream is reopened
    after RECONNECT_SECONDS (the loop ends the session when frames stay away longer than the idle timeout)."""
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    n = 0
    while True:
        pipe = Gst.parse_launch(PIPELINE.format(fps=int(fps)))
        pipe.get_by_name("src").set_property("uri", uri)
        sink, bus = pipe.get_by_name("sink"), pipe.get_bus()
        pipe.set_state(Gst.State.PLAYING)
        try:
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
                bgr, pts = _sample_to_bgr(sample)
                n += 1
                yield bgr, (pts if pts != Gst.CLOCK_TIME_NONE else n)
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
    from enrollment.live import LiveLane, socket_path
    from enrollment.session import Session
    from enrollment.slots import Gates, SlotBoard

    a = parse_args(argv)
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
    submit_fn = make_submit(sock, session, a.camera_id, a.deployment_id, a.config_revision)
    return run_session(frames, models, lane, session, submit_fn, clock, wallclock, status_file=a.status_file)


if __name__ == "__main__":
    sys.exit(main())
