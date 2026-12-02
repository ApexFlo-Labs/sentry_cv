#!/usr/bin/env python3
"""scene_windows._mux on real B-frame H.264 (no engine): compressed frames of <video> read with GStreamer from a
keyframe on, remuxed as the clip server does; the MP4 must have monotonic decode times (no negative stts step) and
start on its first shown frame. 2026-12-02: clips showed blank in players (negative decode step).
    clip_mux_test.py <dir holding scene_windows.py> <video.mp4> <start s> <seconds> <out.mp4>"""
import sys

sys.path.insert(0, sys.argv[1])
import gi  # noqa: E402
gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402
import numpy as np  # noqa: E402
import scene_windows as sw  # noqa: E402

Gst.init(None)
video, t0, secs, outp = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
p = Gst.parse_launch(f"filesrc location={video} ! qtdemux ! h264parse config-interval=-1 ! "
                     "video/x-h264,stream-format=byte-stream,alignment=au ! appsink name=s sync=false")
sink = p.get_by_name("s")
p.set_state(Gst.State.PLAYING)
units, data, caps, started = [], bytearray(), None, False
while True:
    smp = sink.emit("pull-sample")
    if smp is None:
        break
    b = smp.get_buffer()
    caps = caps or smp.get_caps()
    key = not b.has_flags(Gst.BufferFlags.DELTA_UNIT)
    if not started and not (key and b.pts >= t0 * 1e9):
        continue
    started = True
    if b.pts > (t0 + secs) * 1e9 and key:
        break
    ok, m = b.map(Gst.MapFlags.READ)
    data += m.data
    b.unmap(m)
    d = b.dts if b.dts != Gst.CLOCK_TIME_NONE else -1
    units.append((b.pts, d, b.duration if b.duration != Gst.CLOCK_TIME_NONE else -1, int(key), b.get_size()))
p.set_state(Gst.State.NULL)
pad_caps = caps


class _Pad:
    def get_current_caps(self):
        return pad_caps


class _El:
    def get_static_pad(self, _):
        return _Pad()


class _Bin:
    def get_by_name(self, _):
        return _El()


meta = np.array(units, dtype=np.int64).reshape(-1)
out = np.frombuffer(bytes(data), dtype=np.uint8)
body, cs, ce, w, h = sw._mux(Gst, {"bin": _Bin()}, out, meta, len(units), outp)
kd = [u[1] for u in units[:3]]
print(f"units {len(units)} first dts/pts {kd[0]}/{units[0][0]} (keyframe dts < pts: {kd[0] < units[0][0]}) -> "
      f"{len(body)} bytes, start {cs / 1e9:.3f} s, end {ce / 1e9:.3f} s, {w}x{h}")
