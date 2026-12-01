"""Self-test of scene_windows.py without the engine: a fake small-frame ring written as cscene.c writes it, the
window thread on top (no models), then the VideoMAE crop/normalize helpers.
    SCENE_WINDOWS=1 SCENE_SIGLIP_N=0 SCENE_ACTION=0 python3 scene_windows_selftest.py <dir holding scene_windows.py>"""
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import scene_windows as sw  # noqa: E402
from multiprocessing import shared_memory  # noqa: E402

assert sw.ENABLED, "run with SCENE_WINDOWS=1"
shm = shared_memory.SharedMemory(create=True, size=sw.ring_bytes())
h = np.ndarray((sw.HDR // 8,), dtype=np.int64, buffer=shm.buf)
h[:] = 0
W, H = 398, 224


def write(n, pts_ns, value):
    off = sw.HDR + (n % sw.SLOTS) * (64 + sw.SLOT_BYTES)
    sh = np.ndarray((5,), dtype=np.int64, buffer=shm.buf, offset=off)
    sh[0] = 0
    np.ndarray((H, W, 4), dtype=np.uint8, buffer=shm.buf, offset=off + 64)[:] = value
    sh[1], sh[2], sh[3], sh[4] = pts_ns, time.time_ns(), W, H
    sh[0] = n
    h[0] = n


w = sw.Windows("selftest", {"scene_shm": shm.name})
w.start()
fps, seconds = sw.FPS, 13  # 13 s of stream at SCENE_FPS -> 3 closed 4 s windows
for n in range(1, fps * seconds + 1):
    write(n, int((n - 1) * 1e9 / fps), n % 256)
    time.sleep(0.01)
time.sleep(0.5)
s = w.stats
print("stats", s, "ring missed", w.ring.missed)
assert s["windows"] == 3, s
assert s["analysed"] + s["skipped_busy"] == 3, s
assert abs(s["frames"] / s["windows"] - sw.WINDOW_S * fps) <= 1, s
# rebuilt source: timestamps restart -> windows restart, nothing crashes
for n in range(fps * seconds + 1, fps * seconds + 1 + fps * 5):
    write(n, int((n - fps * seconds - 1) * 1e9 / fps), 7)
    time.sleep(0.01)
time.sleep(0.5)
assert w.stats["windows"] == 4, w.stats
# VideoMAE helpers
frames = [(i, 0, np.full((H, W, 3), i, dtype=np.uint8)) for i in range(20)]
crops, pts = sw.action_crops(frames)
assert crops.shape == (16, 224, 224, 3) and crops.dtype == np.uint8 and len(pts) == 16 and pts[0] == 0 and pts[-1] == 19
x = sw.action_input(crops)
assert x.shape == (1, 16, 3, 224, 224) and x.dtype == np.float32
assert sw.pick(20, 4) == [0, 6, 13, 19] and sw.pick(20, 1) == [10]
shm.close()
shm.unlink()
print("SELFTEST PASS")
os._exit(0)
