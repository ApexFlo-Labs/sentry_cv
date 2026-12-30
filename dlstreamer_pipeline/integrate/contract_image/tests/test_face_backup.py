"""Backup face angle after face_backup_patch.py (user decision 2026-12-30).

A face looking down 25-30 degrees (sideways <= 35, roll <= 25) is kept as a BACKUP: used only while the person has no
normal face (down <= 25), never replacing one. Measured 2026-12-29 on 8 videos (702 faces, 111 people): such faces
still match their own person (own cos 0.58 vs 0.25 best other person); camera88 lost good faces 1-2 degrees over 25.

Builds the files exactly as build.sh does (every *_patch.py line, in order, on a copy of integrate/) and runs the real
DlsFaceExtractor.extract() (head pose stubbed to set angles) and the real V8EventPipeline face rules.
Control: TEST_SKIP_PATCH=face_backup_patch.py python3 tests/test_face_backup.py  -> the backup checks fail.
Run: python3 tests/test_face_backup.py   (also collected by pytest)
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

_TMP = Path(tempfile.mkdtemp(prefix="face_backup_"))
_R = _TMP / "integrate"
shutil.copytree(INTEGRATE, _R, ignore=shutil.ignore_patterns(
    "contract_image", "group_ingest", "models", "run", "tools_int8", "ufd", "__pycache__", "*.bin", "*.onnx", "*.mp4"))
for line in (B / "build.sh").read_text().splitlines():
    found = re.match(r'python3 "\$B/([a-z0-9_]+_patch\.py)" "\$R/integrate"', line)
    if found and found.group(1) != os.getenv("TEST_SKIP_PATCH"):
        subprocess.run([sys.executable, str(B / found.group(1)), str(_R)], cwd=B, check=True, capture_output=True)
sys.path[:0] = [str(_R / "v8code"), str(_R), str(B)]
import numpy as np  # noqa: E402

bridge = importlib.import_module("pipeline.dlstreamer_bridge")
events = importlib.import_module("pipeline.v8_events")

FRAME = np.full((720, 1280, 3), 128, np.uint8)
FRAME[300:400, 600:700] = np.random.default_rng(1).integers(0, 255, (100, 100, 3), dtype=np.uint8)  # some texture


class Pose:
    def __init__(self, angles):
        self.angles = angles

    def estimate(self, crop):
        return self.angles


def extract(pitch, yaw=10.0, roll=0.0):
    """One face (90 px wide) through the real extractor, head pose (pitch, yaw, roll); down = negative pitch."""
    x = object.__new__(bridge.DlsFaceExtractor)
    x.telemetry, x._pose, x._evaluated, x._suppressions = None, Pose((pitch, yaw, roll)), True, {}
    x.max_pitch, x.max_yaw, x.max_roll, x.pose_context = 25.0, 35.0, 25.0, 0.20
    x.backup_pitch = 30.0
    x._candidates = {7: bridge.DlsFaceCandidate(bbox=(605.0, 305.0, 695.0, 395.0), embedding=np.ones(512, np.float32),
                                                detector_confidence=0.8, track_id=7)}
    person = SimpleNamespace(metadata={"track_id": 7})
    return x.extract(FRAME, [person])


def test_patch_is_in_the_built_files():
    c = (_R / "gatesc" / "cgates.c").read_text()
    assert "HEAD_POSE_BACKUP_PITCH_DEGREES" in c and c.count("pitch < -fmax(max_pitch, backup_pitch)") == 2
    assert "HEAD_POSE_BACKUP_PITCH_DEGREES" in (_R / "v8code" / "pipeline" / "dlstreamer_bridge.py").read_text()
    assert "face_backup" in (_R / "v8code" / "pipeline" / "v8_events.py").read_text()


def test_normal_face_unchanged():
    faces = extract(-10.0)
    assert len(faces) == 1 and not events._face_is_backup(faces[0])


def test_slightly_down_face_kept_as_backup():
    faces = extract(-27.0)
    assert len(faces) == 1 and events._face_is_backup(faces[0])
    assert faces[0].quality < extract(-10.0)[0].quality  # backup reported with a lower quality


def test_outside_backup_still_rejected():
    assert extract(-31.0) == []          # more than 30 down
    assert extract(27.0) == []           # looking UP 27: not part of the backup (only down was measured)
    assert extract(-27.0, yaw=40.0) == []  # down 27 but turned 40 sideways
    assert extract(-27.0, roll=30.0) == []


def pipeline():
    p = object.__new__(events.V8EventPipeline)
    p.face_candidates, p.face_selection_window, p.feature_cooldown = {}, 2.5, 5.0
    return p


PACKET = SimpleNamespace(frame=FRAME)
BINDING = {"use_case_id": "cam-identity-1", "embedding_profile_ids": [events.PROFILE]}


def offer(p, state, quality, backup, now):
    vector = np.ones(512, np.float32)
    p._offer_face_candidate(PACKET, state, BINDING, vector, quality, (605, 305, 695, 395), now, "cam:1", backup=backup)


def state():
    return {"id": "presence-1", "track_id": 7, "last_feature": {}}


def test_normal_face_replaces_waiting_backup_even_if_lower_quality():
    p, s = pipeline(), state()
    offer(p, s, 0.70, True, 10.0)
    offer(p, s, 0.50, False, 10.5)
    assert p.face_candidates["presence-1"]["backup"] is False and p.face_candidates["presence-1"]["quality"] == 0.50


def test_backup_never_replaces_waiting_normal_face():
    p, s = pipeline(), state()
    offer(p, s, 0.50, False, 10.0)
    offer(p, s, 0.90, True, 10.5)
    assert p.face_candidates["presence-1"]["backup"] is False and p.face_candidates["presence-1"]["quality"] == 0.50


def test_backup_not_sent_once_a_normal_face_was_sent():
    p, s = pipeline(), state()
    s["last_feature"]["face"], s["face_backup_sent"] = (0.40, 0.0), False
    assert not p._face_due(s, 0.95, 100.0, backup=True)   # much better and long after: still no backup


def test_normal_face_sent_right_after_a_backup():
    p, s = pipeline(), state()
    s["last_feature"]["face"], s["face_backup_sent"] = (0.80, 10.0), True
    assert p._face_due(s, 0.50, 11.0, backup=False)       # lower quality, 1 s later: the normal face still goes out


def test_first_face_rules_unchanged():
    p, s = pipeline(), state()
    assert p._face_due(s, 0.40, 0.0, backup=False) and p._face_due(s, 0.40, 0.0, backup=True)
    s["last_feature"]["face"], s["face_backup_sent"] = (0.50, 10.0), False
    assert not p._face_due(s, 0.55, 20.0, backup=False)   # normal after normal: improvement 0.1 still needed
    assert p._face_due(s, 0.61, 20.0, backup=False)
    assert not p._face_due(s, 0.70, 12.0, backup=False)   # and the 5 s cooldown


def test_backup_faces_not_used_for_reconnecting_tracks():
    face = SimpleNamespace(quality=0.9, embedding=np.ones(512, np.float32), pitch_degrees=-27.0)
    assert events._face_is_backup(face)
    assert pipeline()._face_reassociate({}, (0, 0, 1, 1), face, 0.0, set()) is None


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(exc).__name__, exc)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
