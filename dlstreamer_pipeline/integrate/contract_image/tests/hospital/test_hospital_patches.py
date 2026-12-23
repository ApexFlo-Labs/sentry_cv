"""Hospital patches applied to her engine by build.sh (steps 1-2 only, no image)."""
import hashlib
import subprocess
from pathlib import Path

import pytest

from patched_tree import build

PINNED = {
    "yolo11n-pose.xml": "6c209ecbd36c69cac695fce5d3a5e2e88314aa49261b81497cd722100d02dd35",
    "yolo11n-pose.bin": "49f91f00b6639401e7f82465c3c666fe5adb64b267eb6704dbfff96131e8d0e2",
    "staffclassifier.xml": "1e7e915c3a8b12d1593e8732b16fcf46e71011e3a1576b5efe02b8dd0ae5fd83",
    "staffclassifier.bin": "9a146006c37c709e3a8a8a8f66ab746e49dfcb378663682237259b5458d37ecf",
}


@pytest.fixture(scope="session")
def tree(tmp_path_factory):
    return build(tmp_path_factory.mktemp("hos"))


def test_models_patch_applies_once(tree):
    ms = (tree / "integrate/model_server.py").read_text()
    assert "hos_models.KINDS" in ms and "submit_or_skip" in ms
    assert 'ms_paths["fall_pose"]' in (tree / "integrate/integrate9.py").read_text()
    for f in ("hos_models.py", "fall_rules.py", "staff_vote.py"):
        assert (tree / "integrate" / f).is_file()
    subprocess.run(["python3", "-c", "import ast,sys; ast.parse(open(sys.argv[1]).read())",
                    str(tree / "integrate/model_server.py")], check=True)


def test_models_present_and_pinned(tree):
    for name, digest in PINNED.items():
        path = tree / "integrate/models/hospital" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_hos_line_wired(tree):
    src = (tree / "integrate/integrate9.py").read_text()
    assert src.count('"#hos"') >= 5 and src.count("hos_server=") == 2
    assert (tree / "integrate/hos_worker.py").is_file()
    assert 'LINES = (("", "model_server"), ("#scene", "scene_server"), ("#hos", "hos_server"))' in \
        (tree / "integrate/contract_glue.py").read_text()


def test_usecases_patch_applies_once(tree):
    i = tree / "integrate"
    ev = (i / "v8code/pipeline/v8_events.py").read_text()
    assert "self._hospital.role_fields(" in ev and "self._hospital.step(packet" in ev
    assert ev.index('self._hospital.note_point(state["id"], point)') < ev.index('self._zones(packet, state, containing')
    worker = (i / "event_worker_shm.py").read_text()
    for needle in ("hos_worker = _hw.HosWorker(", "hospital.reconfigure(v8.bindings, v8.zones)", "H[110] = int(until * 1e9)",
                   'packet.analytics_state["pts"] = pts', "hos_worker.stop()", '"hos_crop_gone"]'):
        assert needle in worker, needle
    assert worker.count("hospital.reconfigure(v8.bindings, v8.zones)") == 2
    assert '"fall_detected", "fall_recovered"' in (i / "v8code/pipeline/sentinel_v8_handoff.py").read_text()
    assert (i / "hospital.py").is_file()
    for f in ("v8code/pipeline/v8_events.py", "event_worker_shm.py", "v8code/pipeline/sentinel_v8_handoff.py",
              "integrate9.py", "hospital.py", "hos_worker.py"):
        compile((i / f).read_text(), f, "exec")


def test_motion_hold_wired(tree):
    assert (tree / "integrate/integrate9.py").read_text().count("motion_gate.set_hold(c)") == 2


def test_fire_model_gone(tree):
    """V9-hos: no fire/smoke model in the image and no fire inference; the branch's pads stay (identity, no model)."""
    src = (tree / "integrate/integrate9.py").read_text()
    assert "smoke_fire.xml" not in src and "fire_rgb_model_proc" not in src
    assert "identity name=fdet{n} silent=true" in src
    assert "or fire < 1.5" not in src
    assert not list(tree.rglob("smoke_fire*"))  # no fire model or model-proc anywhere in the image tree
    crit = (tree / "integrate/v8code/pipeline/sentinel_v8_handoff.py").read_text()
    assert 'CRITICAL_EVENTS = {"fall_detected", "fall_recovered"}' in crit


CI = Path(__file__).resolve().parents[2]


def test_build_ships_hospital_contract():
    """V9-hos: the image carries the sentry-v9-hos contract; image_schema points at it."""
    build = (CI / "build.sh").read_text()
    assert '"$B/runtime/image_schema_v9_hos"' in build and "ln -s image_schema_v9_hos" in build
    assert '"$B/runtime/image_schema_v9" ' not in build


def test_leftover_drain_cannot_fail_a_live_add(tree):
    src = (tree / "integrate/integrate9.py").read_text()
    assert "contract_glue.drain_leftovers(q)" in src
    start = src.index("    def start_events(c):")
    body = src[start:src.index("args = list(c[\"proc_args\"])", start)]
    assert "q.get_nowait()" not in body


def test_server_replies_with_pose_rows(tree):
    src = (tree / "integrate/model_server.py").read_text()
    assert "hos_models.SERVER_OUTPUT[" in src


def _handoff(tree):
    import importlib.util
    spec = importlib.util.spec_from_file_location("handoff_hos", tree / "integrate/v8code/pipeline/sentinel_v8_handoff.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["handoff_hos"] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


def _req(kind, episode):
    return {"manifest": {"observation": {"event_type": kind, "fall_episode_id": episode}}}


def test_recovery_waits_for_its_detection_and_drops_if_it_failed(tree):
    """Final review I8: a fall_recovered goes to the Delivery Agent only after its fall_detected was acknowledged
    (durable/duplicate); if that detection failed, the recovery is dropped (no orphan recovery)."""
    import threading
    mod = _handoff(tree)
    src = (tree / "integrate/v8code/pipeline/sentinel_v8_handoff.py").read_text()
    for needle in ("FALL_ORDER.admitted(request)", "FALL_ORDER.release(retained.request", "FALL_ORDER.finished(retained.request"):
        assert needle in src, needle
    order = mod.FallOrder(wait_s=2.0)
    order.admitted(_req("fall_detected", "e1"))
    got = []
    t = threading.Thread(target=lambda: got.append(order.release(_req("fall_recovered", "e1"))))
    t.start()
    t.join(0.2)
    assert got == []                                   # held while the detection is in flight
    order.finished(_req("fall_detected", "e1"), False)  # the detection failed
    t.join(2.0)
    assert got == [False]
    order.admitted(_req("fall_detected", "e2"))
    order.finished(_req("fall_detected", "e2"), True)
    assert order.release(_req("fall_recovered", "e2")) is True
    assert order.release(_req("person_feature_sample", None)) is True


def test_hospital_device_switches_reach_the_engine():
    """Final review I11: FALL_POSE_DEVICE / STAFF_DEVICE must pass the worker's environment allow-list."""
    import ast
    src = (CI / "worker_root/services/worker/stream_fleet_openvino.py").read_text()
    names = next(ast.literal_eval(n.value) for n in ast.parse(src).body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PASS")
    assert "FALL_POSE_DEVICE" in names and "STAFF_DEVICE" in names
