#!/usr/bin/env python3
"""Use cases switched LIVE (user request 2026-12-01): a revision that removes / adds use cases must not restart anything.

Runs next to a cost_test.py run of ONE camera (all use cases) and edits its desired state while it runs:
  R2 (after warm-up + 60 s): person_identity (face/body/gait) and scene_search removed
  R3 (60 s later):           both added back
Checks (container log + delivered packages):
  - no event-process restart, no worker restart, no camera removed
  - engine gates: faces + scene off in R2, on again in R3; camera process: models switched live (log lines)
  - packages: person_feature_sample and scene_sample stop in R2 and come back in R3; other events continue
Usage: live_switch_test.py <cost_test outdir> <seconds after ready before R2> <seconds between revisions>
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OUT, WAIT, STEP = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
CFG = OUT / "config" / "desired_state.json"


def ready():
    try:
        port = int(subprocess.run(["podman", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", "dlsint-limits"],
                                  capture_output=True, text=True).stdout.split("APEX_API_PORT=")[1].split()[0])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2) as r:
            return json.load(r).get("ready") is True or r.status == 200
    except Exception:  # noqa: BLE001
        return False


def write(state):
    tmp = CFG.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, CFG)


while not CFG.exists() or not ready():
    time.sleep(2)
t_ready = time.time()
time.sleep(WAIT)
base = json.loads(CFG.read_text())
r2 = json.loads(json.dumps(base))
r2["revision"] = base["revision"] + 1
cam = r2["cameras"][0]
removed = [b["use_case_id"] for b in cam["bindings"] if b["app"] in ("person_identity", "scene_search")]
cam["bindings"] = [b for b in cam["bindings"] if b["app"] not in ("person_identity", "scene_search")]
for b in cam["bindings"]:  # a scene trigger may point at a removed use case
    b.pop("scene_trigger_use_case_ids", None) if b["app"] != "scene_search" else None
write(r2)
t2 = time.time()
print(f"R2 written {t2 - t_ready:.0f} s after ready: removed {removed}", flush=True)
time.sleep(STEP)
r3 = json.loads(json.dumps(base))
r3["revision"] = base["revision"] + 2
write(r3)
t3 = time.time()
print(f"R3 written {t3 - t_ready:.0f} s after ready: all use cases back", flush=True)
(OUT / "live_switch_times.json").write_text(json.dumps({"r1": base["revision"], "t2": t2, "t3": t3}))
