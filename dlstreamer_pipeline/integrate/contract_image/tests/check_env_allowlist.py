#!/usr/bin/env python3
"""The engine runs with an environment ALLOW-LIST (worker_root/services/worker/stream_fleet_openvino.py); a switch that
is not on it is silently off inside the engine, whatever the image sets. (2026-12-04: REID_MISSING=1 was in the image
ENV but never reached the engine; the fix it switches on did nothing.)

Collects every os.getenv("X") / os.environ.get("X") that runs in the engine: inside the replacement strings of
*_patch.py and in our modules copied next to the engine. Then:
  FAIL  a switch the Dockerfile sets (ENV X=...) that is not on the allow-list: the image means it, the engine never sees it
  note  a switch only read (test switch, unset in the image): listed, not an error
Run by build.sh before the image build.   check_env_allowlist.py <contract_image dir>"""
import ast
import re
import sys
from pathlib import Path

C = Path(sys.argv[1])
fleet = (C / "worker_root/services/worker/stream_fleet_openvino.py").read_text()
allowed = set(re.findall(r'"([A-Z][A-Z0-9_]+)"', fleet[:fleet.index("DLS = {")]))
image_env = set(re.findall(r"\b([A-Z][A-Z0-9_]+)=", "\n".join(
    line for line in (C / "Dockerfile").read_text().splitlines() if not line.lstrip().startswith("#"))))
GETENV = r'os\.(?:getenv|environ\.get)\(\s*\\?"([A-Z][A-Z0-9_]+)\\?"'
read = {}
for f in sorted(C.glob("*_patch.py")):  # replacement text = string constants; getenv calls inside them run in the engine
    for node in ast.walk(ast.parse(f.read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for name in re.findall(GETENV, node.value):
                read.setdefault(name, set()).add(f.name)
for f in ("scene_windows.py", "usecase_gates.py", "motion_gate.py", "face_gate.py", "contract_glue.py"):
    p = C / f
    if p.exists():
        for name in re.findall(GETENV, p.read_text()):
            read.setdefault(name, set()).add(f)
fail = 0
for name, files in sorted(read.items()):
    if name in allowed:
        continue
    if name in image_env:
        fail += 1
        print(f"FAIL  {name}: set in the Dockerfile, read in {', '.join(sorted(files))}, NOT on the engine allow-list "
              f"(stream_fleet_openvino.py): the engine never sees it")
    else:
        print(f"note  {name}: read in {', '.join(sorted(files))}, not set in the image, not passed to the engine (test switch)")
print(f"env allow-list: {len(read)} switches read in the engine, {fail} set by the image but dropped")
sys.exit(1 if fail else 0)
