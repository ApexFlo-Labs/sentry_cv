# Scene windows: CV-internal policy

These rules describe how the CV image decides what to send. They are **internal to
the CV** and deliberately **not part of the V9 contract** (2026-12-22, user decision):
Management only sees the inputs (Desired State) and the outputs (scene window
observations, vectors, action scores, MP4 or JPEG evidence). The CV can change
anything here without a contract change, as long as the outputs keep the contract.

## Which windows are sent
- **Active:** the camera's motion gate fires and the picture in the scope (whole
  frame or zone) changes.
- **Settled:** one window once the picture stops changing.
- **Quiet:** one still window per scope after 300 s with no sample, while the stream
  is connected.
- **Unchanged:** nothing between quiet check-ins.
- Under load, a window may be reported as `skipped_pressure` (no evidence, no vectors).

## Clips
- Off by default; the image setting `SCENE_CLIPS=1` turns them on.
- When on: one full-frame MP4 on activity start, a clear new action or scene change,
  or after 600 s of activity without a clip. Otherwise one JPEG from inside the window.
- Quiet and settled windows carry a JPEG.

## Analysis
- 4-second windows; 4 SigLIP2 vectors per window, evenly spread (`SCENE_SIGLIP_N=4`).
- Action model: 16 evenly selected frames from the window; available frames are
  repeated if fewer than 16; the actual source times are reported.
- No model runs on the CPU (GPU/NPU only), for every model, including diagnostics. This rule is
  also kept in the V9 contract (`sceneWindows.deviceRule`, user decision 2026-12-22).
- No aggregate fps cap: every camera is processed at its requested fps.
