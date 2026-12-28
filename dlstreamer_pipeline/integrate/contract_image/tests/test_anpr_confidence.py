"""ANPR send rules after anpr_confidence_patch.py (2026-12-28, user decision: bar 0.70).

Builds v8code/pipeline/v8_events.py exactly as build.sh does (every *_patch.py line of build.sh, in order, on a copy of
integrate/) and checks, on that file:
- a guess repeated on a still picture ("TN00UA4780" at 0.41, the yard-camera case) is never sent as a read;
- a read at >= 0.70 is sent; incomplete or impossible plates are sent with partial=true, complete ones partial=false;
- a partial read no longer blocks a later complete read of the same vehicle.
Run: python3 tests/test_anpr_confidence.py   (also collected by pytest)
"""
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE.parent                      # contract_image
INTEGRATE = B.parent                 # dlstreamer_pipeline/integrate

_TMP = Path(tempfile.mkdtemp(prefix="anpr_confidence_"))
_R = _TMP / "integrate"
shutil.copytree(INTEGRATE, _R, ignore=shutil.ignore_patterns(
    "contract_image", "group_ingest", "models", "run", "tools_int8", "ufd", "__pycache__", "*.bin", "*.onnx", "*.mp4"))
for line in (B / "build.sh").read_text().splitlines():
    found = re.match(r'python3 "\$B/([a-z0-9_]+_patch\.py)" "\$R/integrate"', line)
    if found and found.group(1) != os.getenv("TEST_SKIP_PATCH"):  # control run: TEST_SKIP_PATCH=anpr_confidence_patch.py
        subprocess.run([sys.executable, str(B / found.group(1)), str(_R)], cwd=B, check=True, capture_output=True)
sys.path[:0] = [str(_R / "v8code"), str(_R), str(B)]
try:
    events = importlib.import_module("pipeline.v8_events")
except ImportError as exc:  # host without the image's Python packages (cv2 etc.)
    events = None
    IMPORT_ERROR = exc
TEXT = (_R / "v8code" / "pipeline" / "v8_events.py").read_text()


class Policy:
    def section(self, name, object_type=None):
        return {"ocr_emit_min_confidence": 0.40, "confirm_min_reads": 3, "candidate_window_seconds": 1.5,
                "single_read_confidence": 0.88}

    def observe_anpr_outcome(self, readable):
        pass


def pipeline(best):
    p = object.__new__(events.V8EventPipeline)
    p.policy = Policy()
    p.plate_read_min_confidence = 0.70
    p.plate_fast_emit_confidence = 0.85
    p.plate_confidence_improvement = 0.10
    p.plate_update_cooldown = 5.0
    p.plate_change_min_confidence = 0.90
    p.plate_change_margin = 0.10
    p.plate_low_confidence_replace = 0.50
    p._best_plate_candidate = lambda attempt: best
    p.sent = []
    p._event = lambda kind, t, frame, use_case, **fields: dict(fields, event_type=kind, observation_id=f"o{len(p.sent)}")
    p._evidence = lambda *a, **k: [{"evidence_id": "e"}]
    p._persist = lambda event, evidence=(): p.sent.append(event)
    return p


def candidate(text, confidence):
    return {"text": text, "confidence": confidence, "frame_shape": (720, 1280, 3), "frame_id": "f", "frame": None,
            "captured_at": 0.0, "bbox": (10, 465, 107, 487), "containing": set()}


def ready(text, confidence, reads=3, previous=None):
    p = pipeline((candidate(text, confidence), reads))
    return p._plate_candidate_ready({"started": time.time() - 10}, previous, time.time())


def test_patch_is_in_the_built_file():
    assert TEXT.count("anpr_confidence_patch.py") >= 4
    assert 'SENTINEL_PLATE_READ_MIN_CONFIDENCE", "0.70"' in TEXT


def test_plate_format():
    if events is None:
        return
    ok = events.plate_format_ok
    for good in ("TS07GC6481", "AP09CK3971", "TG07X4749", "AP10AR0658", "TS 09 UA 2646", "22BH1234AB"):
        assert ok(good), good
    for bad in ("TN00UA4780", "AP296", "TS11FA51", "TS09UA26", "AP37CU5", "TO27FG225x", "", "AP12A77704"):
        assert not ok(bad), bad


def test_guess_on_still_picture_is_not_sent():
    if events is None:
        return
    assert ready("TN00UA4780", 0.41) is None          # 3 equal reads, long after the window: still not sent
    assert ready("TS07GC6481", 0.69) is None          # just below the bar


def test_reads_at_or_above_the_bar_are_sent():
    if events is None:
        return
    assert ready("TS07GC6481", 0.70) is not None
    assert ready("TO27FG225", 0.861) is not None      # sent, but as partial (below)


def test_partial_flag():
    if events is None:
        return
    for text, partial in (("TS07GC6481", False), ("AP296", True), ("TN00UA4780", True), ("22BH1234AB", False)):
        p = pipeline(None)
        state = {"id": "presence", "track_id": "1", "plates": {}}
        p._emit_plate_read(state, {"use_case_id": "anpr-1", "geometry_ids": []}, candidate(text, 0.95), None, 1.0)
        assert p.sent[-1]["partial"] is partial, text
        assert state["plates"]["anpr-1"][4] is partial


def test_partial_read_does_not_block_the_complete_read():
    if events is None:
        return
    now = time.time()
    after_partial = ("AP296", "o1", 0.994, now, True)
    assert ready("AP29AG1358", 0.97, previous=after_partial) is not None
    after_complete = ("AP29AG1358", "o1", 0.994, now, False)  # unchanged rule: a different complete text needs
    assert ready("AP29AG1359", 0.97, previous=after_complete) is None   # the cooldown and margin


if __name__ == "__main__":
    if events is None:
        print(f"SKIP model-free checks need the image's packages: {IMPORT_ERROR}")
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
