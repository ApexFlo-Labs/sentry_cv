"""Face timer after face_schedule_patch.py (2026-12-29): a face the engine already found is always used.

Builds face_samples.py / dlstreamer_bridge.py exactly as build.sh does (every *_patch.py line, in order, on a copy of
integrate/) and runs the real FaceSamplePipeline.process() frame by frame with a controlled clock, as on camera88:
a person is visible, the engine evaluates faces every 0.5 s (FACE_INTERVAL=5 at 10 fps) but rejects them (head pose),
then finds one good face. Before the patch the scheduler had backed off (0.6 s, 1.5 s after 10 s, 5 s after 30 s) and
the good face was dropped when the person was not due.
Control: TEST_SKIP_PATCH=face_schedule_patch.py python3 tests/test_face_schedule.py  -> the face-dropped checks fail.
Run: python3 tests/test_face_schedule.py   (also collected by pytest)
"""
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
B = HERE.parent
INTEGRATE = B.parent

_TMP = Path(tempfile.mkdtemp(prefix="face_schedule_"))
_R = _TMP / "integrate"
shutil.copytree(INTEGRATE, _R, ignore=shutil.ignore_patterns(
    "contract_image", "group_ingest", "models", "run", "tools_int8", "ufd", "__pycache__", "*.bin", "*.onnx", "*.mp4"))
for line in (B / "build.sh").read_text().splitlines():
    found = re.match(r'python3 "\$B/([a-z0-9_]+_patch\.py)" "\$R/integrate"', line)
    if found and found.group(1) != os.getenv("TEST_SKIP_PATCH"):
        subprocess.run([sys.executable, str(B / found.group(1)), str(_R)], cwd=B, check=True, capture_output=True)
sys.path[:0] = [str(_R / "v8code"), str(_R), str(B)]
try:
    import numpy as np
    fs = importlib.import_module("pipeline.face_samples")
except ImportError as exc:  # host without the image's Python packages
    fs = None
    IMPORT_ERROR = exc


class Extractor:
    """The image's DlsFaceExtractor as process() sees it: faces come from the engine (metadata-driven)."""
    metadata_driven = True
    dimension = 512

    def __init__(self):
        self._candidates, self.evaluated = {}, True

    def candidate_track_ids(self):
        return set(self._candidates)

    def prepare(self, evaluated, candidates):
        self.evaluated, self._candidates = evaluated, {c: True for c in candidates}

    def extract(self, frame, people):
        out = []
        for person in people:
            track = int(person.metadata["track_id"])
            if track in self._candidates:
                vector = np.ones(512, np.float32) / np.sqrt(512)
                out.append(SimpleNamespace(track_id=track, quality=0.6, embedding=vector, bbox=(0, 0, 80, 80)))
        self._candidates = {}
        return out

    def drain_suppressions(self):
        return {}


def pipeline():
    p = object.__new__(fs.FaceSamplePipeline)
    p.extractor, p.adaptive_scheduler = Extractor(), fs.AdaptiveFaceScheduler()
    p.metrics = SimpleNamespace(suppressed=lambda *a: None, tracks=lambda *a: None)
    p.camera_config, p.interval, p.enable_legacy_delivery, p.pending_candidates = {}, 1, False, {}
    p.cooldown, p.min_quality, p.preferred_quality, p.selection_window = 5.0, 0.35, 0.65, 2.5
    p.material_change_threshold, p.v7_improvement_threshold = 0.1, 0.1
    return p


PERSON = SimpleNamespace(model_name="vehicle", class_name="pedestrian", metadata={"track_id": 7}, bbox=(100, 100, 300, 700))


def run(face_times, end=40.0, step=0.5):
    """Evaluated frames every `step` s from t=0 with the person visible; a good face only at face_times.
    Returns the times at which process() used a face."""
    p, used, t = pipeline(), [], 0.0
    real_time = fs.time.time
    try:
        while t <= end + 1e-9:
            fs.time.time = lambda t=t: 1_000_000.0 + t
            p.extractor.prepare(True, [7] if any(abs(t - f) < 1e-6 for f in face_times) else [])
            packet = SimpleNamespace(frame=np.zeros((1520, 2688, 3), np.uint8), index=int(t / step), analytics_state={})
            if p.process(packet, [PERSON]):
                used.append(round(t, 1))
            t += step
    finally:
        fs.time.time = real_time
    return used


def skip():
    if fs is None:
        print(f"SKIP (no image packages: {IMPORT_ERROR})")
        return True
    return False


def test_patch_is_in_the_built_files():
    assert "face_schedule_patch.py" in (_R / "v8code/pipeline/face_samples.py").read_text()
    assert "def candidate_track_ids" in (_R / "v8code/pipeline/dlstreamer_bridge.py").read_text()


def test_first_good_face_after_long_rejection_is_used():
    """camera88: people stand 30+ s with pose-rejected faces; the first good face must be used."""
    if skip():
        return
    for when in (12.5, 20.5, 35.0, 36.5):
        assert run([when]) == [when], f"good face at {when} s dropped"


def test_good_face_early_is_used():
    """Faces every 0.5 s vs a 0.6 s search interval: the face on an 'off' slot must not be dropped."""
    if skip():
        return
    assert run([0.5], end=5.0) == [0.5]


def test_one_sample_rules_unchanged():
    """Equal-quality faces after the first: the selection / improvement rules still hold them back (not every face)."""
    if skip():
        return
    used = run([float(x) / 2 for x in range(0, 81)])
    assert used[0] == 0.0
    assert len(used) < 20, used


if __name__ == "__main__":
    failed = 0
    for name, test in sorted((k, v) for k, v in globals().items() if k.startswith("test_")):
        try:
            test()
            print("PASS", name)
        except AssertionError as exc:
            failed += 1
            print("FAIL", name, exc)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
