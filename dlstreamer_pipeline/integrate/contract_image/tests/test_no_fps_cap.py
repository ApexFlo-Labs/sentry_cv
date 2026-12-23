#!/usr/bin/env python3
"""No aggregate FPS cap (user decision 2026-12-17): desired states above 64 fps in total are accepted as asked.
Builds V9 desired states from the contract example (runtime/image_schema_v9_hos/desired-state.example.json) with N cameras
at F fps and loads them through the runtime's DesiredStateValidator. Usage: python3 tests/test_no_fps_cap.py"""
import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "runtime"))
sys.path.insert(0, str(HERE))  # face_profile.py (the image copies it into runtime/)
sys.path.insert(0, str(HERE / "runtime" / "traffic_pilot_runtime"))
from traffic_pilot_runtime.desired_state import DesiredStateValidator  # noqa: E402

EXAMPLE = json.loads((HERE / "runtime/image_schema_v9_hos/desired-state.example.json").read_text())


def state(n, fps):
    base = EXAMPLE["cameras"][0]
    cams = []
    for i in range(n):
        cid = f"cam-{i + 1:02d}"
        cam = json.loads(json.dumps(base).replace(base["camera_id"], cid))
        cam["fps"] = fps
        umap = {b["use_case_id"]: f"{cid}-{b['use_case_id']}" for b in cam["bindings"]}
        for b in cam["bindings"]:
            b["use_case_id"] = umap[b["use_case_id"]]
            if "scene_trigger_use_case_ids" in b:
                b["scene_trigger_use_case_ids"] = [umap.get(x, x) for x in b["scene_trigger_use_case_ids"]]
        cams.append(cam)
    out = copy.deepcopy(EXAMPLE)
    out["cameras"] = cams
    return out


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        secrets = Path(tmp, "cameras"); secrets.mkdir()
        for i in range(60):
            Path(secrets, f"cam-{i + 1:02d}.url").write_text("rtsp://127.0.0.1:8554/x\n")
        class V(DesiredStateValidator):  # contract path /run/secrets/sentinel/cameras -> this test's folder
            def _validate_source(self, camera_id, value):
                return super()._validate_source(camera_id, value.replace("/run/secrets/sentinel/cameras", str(secrets)))
        v = V(secrets)
        for n, fps in ((8, 8), (9, 8), (16, 10), (50, 10)):
            data = state(n, fps)
            for c in data["cameras"]:
                c["source"] = f"file:/run/secrets/sentinel/cameras/{c['camera_id']}.url"
            p = Path(tmp, "ds.json"); p.write_text(json.dumps(data))
            try:
                d = v.load(p)
                total = sum(c.fps for c in d.cameras)
                ok = len(d.cameras) == n and all(c.fps == fps for c in d.cameras)
                print(f"{'PASS' if ok else 'FAIL'} {n} cameras x {fps} fps = {total:.0f} fps total: accepted, every camera at {fps} fps")
                failed += not ok
            except ValueError as exc:
                print(f"FAIL {n} cameras x {fps} fps = {n * fps} fps total: rejected: {exc}")
                failed += 1
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
