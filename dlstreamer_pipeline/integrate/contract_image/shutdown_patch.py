#!/usr/bin/env python3
"""Clean engine shutdown (user request 2026-12-01: the "Segmentation fault" at every container stop).

Cause (measured 2026-12-01, 1 camera, 30 s, podman stop): her C on-demand frame thread (cgates.c ondemand_thread,
PIX_ON_DEMAND=1) loops forever; after the graph goes to NULL it can still copy a held GPU frame whose VA memory is torn
down -> SIGSEGV in a C thread while main() frees the shared memory. With PIX_ON_DEMAND=0 the same stop exits 0 cleanly.
Fix: the thread loops only while r->ondemand is set and marks its exit; creader_shutdown() stops it, waits for it and
releases the held frames; main() calls it for every branch BEFORE the graph goes to NULL.
Applied after usecase_patch.py; every replacement must match exactly once, or the build stops.

    shutdown_patch.py <context>/home/chandana_optimization/integrate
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
patch(root / "gatesc" / "cgates.c", [
    ("    extern void *gst_mini_object_ref(void *o);\n    while (1) {\n        int did = 0;\n",
     "    extern void *gst_mini_object_ref(void *o);\n"
     "    while (__atomic_load_n(&r->ondemand, __ATOMIC_ACQUIRE)) {  /* shutdown_patch.py: stops when ondemand is cleared */\n"
     "        int did = 0;\n"),
    ("        if (!did) { struct timespec ts = {0, 500000}; nanosleep(&ts, 0); }\n    }\n    return 0;\n}\n",
     "        if (!did) { struct timespec ts = {0, 500000}; nanosleep(&ts, 0); }\n    }\n"
     "    __atomic_store_n(&r->thread_started, 0, __ATOMIC_RELEASE);  /* shutdown_patch.py: exited */\n"
     "    return 0;\n}\n"
     "/* shutdown_patch.py: stop the on-demand thread (wait up to 1 s) and release the held GPU frames, before the graph\n"
     "   goes to NULL; no frame is copied after this. */\n"
     "void creader_shutdown(void *rv) {\n"
     "    Reader *r = rv;\n"
     "    extern void gst_mini_object_unref(void *o);\n"
     "    __atomic_store_n(&r->ondemand, 0, __ATOMIC_RELEASE);\n"
     "    for (int i = 0; i < 1000 && __atomic_load_n(&r->thread_started, __ATOMIC_ACQUIRE); i++) {\n"
     "        struct timespec ts = {0, 1000000}; nanosleep(&ts, 0);\n"
     "    }\n"
     "    while (__atomic_exchange_n(&r->lock, 1, __ATOMIC_ACQUIRE)) ;\n"
     "    for (int k = 0; k < 16; k++) if (r->held[k]) { gst_mini_object_unref(r->held[k]); r->held[k] = 0; }\n"
     "    __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE);\n"
     "}\n"),
])
patch(root / "integrate9.py", [
    ("    signal.alarm(15)\n    pipeline.set_state(Gst.State.NULL)\n",
     "    signal.alarm(15)\n"
     "    cg.creader_shutdown.argtypes = [ctypes.c_void_p]  # shutdown_patch.py: C frame threads stopped before NULL\n"
     "    for c in slots:\n"
     "        if c.get(\"creader\"):\n"
     "            cg.creader_shutdown(ctypes.c_void_p(c[\"creader\"]))\n"
     "    pipeline.set_state(Gst.State.NULL)\n"),
])
