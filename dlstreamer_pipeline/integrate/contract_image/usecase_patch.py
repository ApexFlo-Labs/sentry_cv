#!/usr/bin/env python3
"""Use-case gates (user decision 2026-12-01; design in usecase_gates.py): a camera's fire, plate, face and scene steps
run only when its desired state has the use case; switched at start, on a live camera add and LIVE on every revision.
Applied after scene_patch.py; every replacement must match exactly once, or the build stops.

    usecase_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path

from patchlib import patch  # the shared exact-replacement helper


root = Path(sys.argv[1])
cg = root / "gatesc" / "cgates.c"
cg.write_text(cg.read_text(encoding="utf-8") + (Path(__file__).resolve().parent / "cgate.c").read_text(encoding="utf-8"),
              encoding="utf-8")
print(f"appended cgate.c to {cg}")

APPLY = ("usecase_gates.attach_plates(cg, c)\n", "usecase_gates.apply(cg, c, pipeline, FACE_INTERVAL, log)\n")
patch(root / "integrate9.py", [
    ("import scene_windows  # scene_patch.py (SCENE_WINDOWS=1)\n",
     "import scene_windows  # scene_patch.py (SCENE_WINDOWS=1)\nimport usecase_gates  # usecase_patch.py\n"),
    ('            cg.cplate_config_change.argtypes =', '            c["plate_selector"] = sel\n            cg.cplate_config_change.argtypes ='),
    ('            sel = cg.cplate_attach_select(src("pv"), PLATE_VEH_MIN_W)\n',
     '            sel = cg.cplate_attach_select(src("pv"), PLATE_VEH_MIN_W)\n            c["plate_selector"] = sel\n'),
    # the fire branch's head gets a name, so its gate sits before the GPU scaling
    ("\"t. ! queue leaky=downstream max-size-buffers=2 ! videorate drop-only=true skip-to-first=true max-rate=2 ! vapostproc add-borders=true \"",
     "\"t. ! queue name=fireq leaky=downstream max-size-buffers=2 ! videorate drop-only=true skip-to-first=true max-rate=2 ! vapostproc add-borders=true \""),
    # every (re)built camera source: gates on its fire branch and scene tap
    ("        cam[\"t0\"], cam[\"seen\"] = time.time(), False\n",
     "        usecase_gates.attach_source(cg, cam)  # usecase_patch.py\n"
     "        cam[\"t0\"], cam[\"seen\"] = time.time(), False\n"),
    # cameras at start
    ("    for c in cams:\n        c[\"inbox\"] = ctx.Queue(QUEUE_MAX)\n",
     "    for c in cams:  # usecase_patch.py: each camera's steps from its use cases\n"
     "        " + APPLY[0] + "        " + APPLY[1] +
     "    for c in cams:\n        c[\"inbox\"] = ctx.Queue(QUEUE_MAX)\n"),
    # camera added live
    ("            ms_requests.put((\"__add__\", c[\"name\"] + \"#scene\", contract_glue.ConnReply(writer_end)))\n"
     "        c[\"inbox\"] = ctx.Queue(QUEUE_MAX)\n",
     "            ms_requests.put((\"__add__\", c[\"name\"] + \"#scene\", contract_glue.ConnReply(writer_end)))\n"
     "        " + APPLY[0] + "        " + APPLY[1] +
     "        c[\"inbox\"] = ctx.Queue(QUEUE_MAX)\n"),
    # new revision: switched live (no rebuild, no restart of the engine)
    ("            c[\"config\"] = config\n            args = list(c[\"proc_args\"])\n",
     "            c[\"config\"] = config\n"
     "            usecase_gates.apply(cg, c, pipeline, FACE_INTERVAL, log)  # usecase_patch.py: live\n"
     "            args = list(c[\"proc_args\"])\n"),
])
