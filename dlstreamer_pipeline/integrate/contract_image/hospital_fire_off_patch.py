"""V9-hos (design 5.1, 8.8): fire/smoke removed from the hospital build.
  - The per-camera fire detector element becomes a pass-through with the same name (identity name=fdet<n>): no
    smoke_fire model in the image, never any fire inference. The branch's other elements and pads (fmc, fevt, the C
    reader's fire ring, the motion gate's fire probe) stay, so start, live add, reconnect and remove keep working
    unchanged; usecase_gates.needs() never turns fire on, so the camera's fire branch drops every frame at its head
    (before the GPU scaling) and the motion gate does not wait for fire results (review fix F1).
  - The engine's off-target check no longer requires 1.5 fire frames/s per camera.
  - Delivery: the critical events are the fall events only.
Applied after every V9 patch and after hospital_usecases_patch.py.
    python3 hospital_fire_off_patch.py <integrate dir>"""
import sys
from pathlib import Path

from patchlib import patch

GRAPH = [(
    "{FIRE_CONV}gvadetect name=fdet{n} model={M}/smoke_fire.xml model-proc={P}/fire_rgb_model_proc.json \"\n"
    "                     f\"device={FIRE_DEV} pre-process-backend=opencv threshold=0.35 model-instance-id=fire-shared ! ",
    "{FIRE_CONV}identity name=fdet{n} silent=true ! \"  # hospital_fire_off_patch.py: no fire model\n"
    "                     f\""), (
    " or done / REPORT < cam[\"fps\"] * 0.9 or fire < 1.5:",
    " or done / REPORT < cam[\"fps\"] * 0.9:  # hospital_fire_off_patch.py: no fire rate")]
DELIVERY = [(
    'CRITICAL_EVENTS = {"fire_smoke_suspected", "fire_smoke_cleared", "fall_detected", "fall_recovered"}',
    'CRITICAL_EVENTS = {"fall_detected", "fall_recovered"}')]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "integrate9.py", GRAPH)
    patch(root / "v8code/pipeline/sentinel_v8_handoff.py", DELIVERY)
