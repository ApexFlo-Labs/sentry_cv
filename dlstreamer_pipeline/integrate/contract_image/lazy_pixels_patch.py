#!/usr/bin/env python3
"""A frame the engine no longer holds costs only its PICTURES, not its events (user request 2026-12-03).

Her lazy-pixel mode (PIX_LAZY=1) fetches a frame's pixels only when her V8 code crops or encodes it. The engine holds
the last PIX_HELD (16) frames per camera (~1.6 s at 10 fps); when the camera process is further behind (start-up
warm-up, a burst of work), the fetch failed with RuntimeError("lazy pixels: frame no longer held by the engine"), which
aborted v8.process for that frame: every event of the frame after the failing crop/picture was lost (seen 1-6 times
per test run, mostly in the first seconds after start).

Now:
  - a crop of a gone frame is "no crop" (None, None) - her V8 code already skips subjects without a crop;
  - a picture of a gone frame is left out: the event is still sent without it (contract: only scene windows require
    evidence); vectors pointing at that picture are left out with it; a scene/person sample left without any vector
    is not sent (it would carry nothing);
  - a copy of a gone frame (her plate code keeps packet.frame.copy() for later) is a size-only stand-in that behaves the
    same way;
  - counted (stats pix_gone_*) and logged (first 5 per camera).
Applied after live_models_patch.py; every replacement must match exactly once, or the build stops.

    lazy_pixels_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path


def patch(path, edits):
    text = path.read_text(encoding="utf-8")
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            sys.exit(f"PATCH FAILED {path.name}: expected 1 match, found {n}:\n{old}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"patched {path} ({len(edits)} edits)")


root = Path(sys.argv[1])
# every "frame no longer held" raise (her code and earlier patches add several) becomes the dedicated exception
ew = root / "event_worker_shm.py"
_t = ew.read_text(encoding="utf-8")
_n = _t.count('raise RuntimeError("lazy pixels:')
if _n < 1:
    sys.exit("PATCH FAILED event_worker_shm.py: no 'lazy pixels' raise found")
ew.write_text(_t.replace('raise RuntimeError("lazy pixels:', 'raise _PixelsGone("lazy pixels:'), encoding="utf-8")
print(f"lazy pixels: {_n} raise sites now raise _PixelsGone")
patch(root / "event_worker_shm.py", [
    # stats counters
    ('"plates_gated", "plates_noparent"]',
     '"plates_gated", "plates_noparent", "pix_gone_crop", "pix_gone_copy", "pix_gone_evidence", "pix_gone_event_dropped"]'),
    # a dedicated exception + a size-only stand-in for a gone frame
    ('''        def _materialize(arr):
''', '''        class _PixelsGone(RuntimeError):  # lazy_pixels_patch.py: the engine no longer holds this frame
            pass

        class _GoneFrame(np.ndarray):
            """Size-only stand-in for a frame whose pixels are gone (a broadcast zero: no memory, never encoded)."""

        gone_logged = [0]

        def _gone_note(what):
            add("pix_gone_" + what, 1)
            if gone_logged[0] < 5:
                gone_logged[0] += 1
                print(f"{time.strftime('%T')} {name}: frame no longer held by the engine: {what} skipped, the frame's "
                      f"events are still sent", flush=True)

        def _materialize(arr):
'''),
    ('''            def copy(self, order="C"):
                real = _materialize(self)''',
     '''            def copy(self, order="C"):
                try:
                    real = _materialize(self)
                except _PixelsGone:
                    _gone_note("copy")
                    return np.broadcast_to(lazy_zero, tuple(self.shape[:2]) + (3,)).view(_GoneFrame)'''),
    # the engine waits up to 300 ms for a frame not yet in its hold (below): the event side waits a bit longer
    ("            wait_s = max(wait_s, 0.08)", "            wait_s = max(wait_s, 0.35)  # lazy_pixels_patch.py (was 0.08)"),
    ("    def wait_slot(pts, tag, timeout=0.08):", "    def wait_slot(pts, tag, timeout=0.35):  # lazy_pixels_patch.py (was 0.08)"),
    # crops, pictures and packages: wrap her helpers once they are installed
    ('''        _ve.V8EventPipeline._evidence = _lazy_evidence
''', '''        _ve.V8EventPipeline._evidence = _lazy_evidence
        _crop_prev, _evidence_prev, _persist_prev = (_ve.V8EventPipeline._crop, _ve.V8EventPipeline._evidence,
                                                     _ve.V8EventPipeline._persist)

        def _safe_crop(frame, box):
            if isinstance(frame, _GoneFrame):
                _gone_note("crop")
                return None, None
            try:
                return _crop_prev(frame, box)
            except _PixelsGone:
                _gone_note("crop")
                return None, None

        def _safe_evidence(self, event, frame_id, image, kind, bounds, frame_shape, now, *, content_key=None):
            if not isinstance(image, _GoneFrame):
                try:
                    return _evidence_prev(self, event, frame_id, image, kind, bounds, frame_shape, now,
                                          content_key=content_key)
                except _PixelsGone:
                    pass
            _gone_note("evidence")
            return {"evidence_id": str(_uuid.uuid4()), "_pixels_gone": True}, None

        def _safe_persist(self, event, evidence=(), embeddings=()):
            evidence, embeddings = list(evidence), list(embeddings)
            gone = {m[0]["evidence_id"] for m in evidence if m[0].get("_pixels_gone")}
            if gone:  # the event goes without the missing pictures and the vectors that point at them
                evidence = [m for m in evidence if m[0]["evidence_id"] not in gone]
                embeddings = [e for e in embeddings if e.get("evidence_id") not in gone]
                event["evidence_ids"] = [i for i in event.get("evidence_ids") or [] if i not in gone]
                if "embedding_ids" in event:
                    kept = {e["embedding_id"] for e in embeddings}
                    event["embedding_ids"] = [i for i in event["embedding_ids"] if i in kept]
                if event.get("event_type") in ("scene_sample", "person_feature_sample") and not embeddings:
                    add("pix_gone_event_dropped", 1)  # a sample without any vector carries nothing
                    return None
            return _persist_prev(self, event, evidence, embeddings)

        _ve.V8EventPipeline._crop = staticmethod(_safe_crop)
        _ve.V8EventPipeline._evidence = _safe_evidence
        _ve.V8EventPipeline._persist = _safe_persist
'''),
])

# the engine may hold up to 64 frames per camera (her cap was 16 = 1.6 s at 10 fps); the image sets PIX_HELD=48 (4.8 s:
# start-up stalls of the camera process measured up to several seconds). Held frames are GPU frames already decoded:
# ~3 MB each at 1080p NV12, +100 MB per camera for 48 instead of 16. The shutdown release follows the new size.
patch(root / "gatesc" / "cgates.c", [
    ("void *held[16]; long long held_pts[16];", "void *held[64]; long long held_pts[64];  /* lazy_pixels_patch.py: up to 64 */"),
    ("r->nheld = nheld > 16 ? 16 : nheld < 2 ? 2 : nheld;", "r->nheld = nheld > 64 ? 64 : nheld < 2 ? 2 : nheld;"),
    ("for (int k = 0; k < 16; k++) if (r->held[k]) { gst_mini_object_unref(r->held[k]); r->held[k] = 0; }",
     "for (int k = 0; k < 64; k++) if (r->held[k]) { gst_mini_object_unref(r->held[k]); r->held[k] = 0; }"),
    # diagnosis on every box: the first 10 misses per camera say what was asked and what was held
    ("            if (!buf) { __atomic_add_fetch(&hdr(r)[11], 1, __ATOMIC_RELAXED); continue; }  /* requested frame no longer held */",
     "            if (!buf) {  /* requested frame no longer held (lazy_pixels_patch.py: first 10 per camera logged) */\n"
     "                long misses = __atomic_add_fetch(&hdr(r)[11], 1, __ATOMIC_RELAXED);\n"
     "                if (misses <= 10) {\n"
     "                    long long lo = -1, hi = -1; int n = 0;\n"
     "                    while (__atomic_exchange_n(&r->lock, 1, __ATOMIC_ACQUIRE)) ;\n"
     "                    for (int k = 0; k < r->nheld; k++) if (r->held[k]) { n++; long long p = r->held_pts[k];\n"
     "                        if (lo < 0 || p < lo) lo = p; if (p > hi) hi = p; }\n"
     "                    long w = r->held_w;\n"
     "                    __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE);\n"
     "                    fprintf(stderr, \"pix miss %ld: wanted pts %.3f s, held %d of %d frames (%.3f..%.3f s), frames held so far %ld\\n\",\n"
     "                            misses, want / 1e9, n, r->nheld, lo / 1e9, hi / 1e9, w);\n"
     "                }\n"
     "                continue;\n"
     "            }"),
    # measured 2026-12-03: misses asked for a frame NEWER than the newest held (wanted 56.200 s, held ..56.100 s): the
    # event branch can be a few ms ahead of the hold branch; the engine answered at once. Now such a request waits.
    ("long req_done[64]; int thread_started;", "long req_done[64]; long long req_wait_seq[64], req_wait_ns[64]; int thread_started;"),
    ("            r->req_done[i] = seq; did = 1;\n            void *buf = 0; long long pts = -1;",
     "            void *buf = 0; long long pts = -1;"),
    ("            long best = -1;\n", "            long best = -1; long long newest = -1;\n"),
    ("                if (!r->held[k]) continue;\n", "                if (!r->held[k]) continue;\n                if (r->held_pts[k] > newest) newest = r->held_pts[k];\n"),
    ("            if (!buf) {  /* requested frame no longer held (lazy_pixels_patch.py: first 10 per camera logged) */\n",
     "            if (!buf && want >= 0 && want > newest) {  /* not in the hold YET: retried on later passes, up to 300 ms */\n"
     "                struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now);\n"
     "                long long t = now.tv_sec * 1000000000LL + now.tv_nsec;\n"
     "                if (r->req_wait_seq[i] != seq) { r->req_wait_seq[i] = seq; r->req_wait_ns[i] = t; }\n"
     "                if (t - r->req_wait_ns[i] < 300000000LL) continue;\n"
     "            }\n"
     "            r->req_done[i] = seq; did = 1;\n"
     "            if (!buf) {  /* requested frame no longer held (lazy_pixels_patch.py: first 10 per camera logged) */\n"),
])
