# DL Streamer pipeline

One GStreamer / DL Streamer pipeline for all cameras. On the Core Ultra 9 285H box it runs 20 cameras at
10 fps with every model, using the FP16 detector: 240 inferences/s (200 primary + 40 fire/smoke), GPU
compute ~98%, whole-system CPU ~37%, pipeline memory ~1.9 GB. Capacity tops out at ~254/s.
Report: DL Streamer Pipeline.pdf.

## How it works

- Decode on the GPU (VA-API). Frames stay in GPU memory for primary detection (zero-copy).
- Each camera is capped at 10 fps right after decode; extra frames are dropped before any inference.
- One detector instance (`model-instance-id`) is shared by all cameras.
- Boxes are decoded by DL Streamer's C++ post-processing and stay as frame metadata. No Python runs on
  the main path.
- Tracker, then face detection (SCRFD, decode inside the model) on person boxes every 43rd frame, then
  face alignment + AdaFace in one model on the NPU.
- Fire/smoke branch: 2 fps per camera, scaled to 320x320 on the GPU, then the model on the GPU.
- Secondary branch: 1 fps per camera (7 of 10 frames used = 0.7 fps), boxes read in Python, frame scaled
  to 640x360 on the GPU, then `edge_app/secondary.py` (plates + OCR, ReID, gait, scene on the NPU),
  unchanged.

`pipeline_2cameras.txt` is the exact pipeline for 2 cameras; the same block repeats for each camera.

## Files

| File | Purpose |
| --- | --- |
| run_cascade.sh | builds and runs the pipeline; prints fps, per-stream fps, CPU, NPU, GPU engines, RAM, secondary rates |
| run_grouped.sh | opt-in `gvastreammux`/`gvastreamdemux` implementation for true cross-camera group batches |
| secondary_branch.py, sec_shared.py | gvapython entry + shared state for the secondary branch (one model set, one worker) |
| sec_summary.py | secondary rates from a run log |
| v11_model_proc.json | 9-class detector labels, RGB input |
| fire_rgb_model_proc.json | fire/smoke, RGB input |
| scrfd_top1_proc.json | face detector (decode + top-1 face inside the model) |
| tools/prepare_v11.py | fixes the traffic-v11 detector (vehicle_yolo26n_fp16_dynamic) to 1x3x640x640 |
| tools/prepare_top1.py, tools/prepare_align.py | build the face detector with in-model decode and the alignment + AdaFace model |
| tools/quantize_det.py, tools/quantize_det2.py | INT8 detector builds (tests only; not used) |
| tools/compare_det.py, tools/det_variant_check.sh | box-by-box output check of two detector builds |
| tools/gpu_busy.py | GPU engine busy % for one process |

## Models

Not committed (binary). On the box they are in `~/chandana_optimization/cascade/models/`
(also `~/chandana_optimization/dlstreamer_pipeline_share/models/`): `vehicle_v11_static`,
`scrfd_top1x_u8`, `face_align_u8`. The tools above rebuild them from `models/traffic-v11/` and the face
models. The secondary models are the repo's `models/` (read from `/home/admin1/sentry_cv/models`).

## Run (on the box, RTSP streams cam01..cam10 on port 8654)

```
cd ~/chandana_optimization/cascade
env DET_MODEL=$PWD/models/vehicle_v11_static.xml DET_PROC_FILE=$PWD/v11_model_proc.json DET_SHARED=1 CAP=10 \
    COUNT=0 NIREQ=8 QMAX=8 PRE=opencv ADA_DEV=NPU SCRFD_DEV=GPU ALIGN=1 \
    FIRE_DEV=GPU FIRE_FPS=2 FIRE_PROC_FILE=$PWD/fire_rgb_model_proc.json FIRE_SCALE=1 FIRE_COUNT=1 \
    SEC=1 FINT=43 ./run_cascade.sh 20 150 faces
```

`PRINT_ONLY=1` prints the pipeline without running it. Paths currently point to `~/chandana_optimization`
on the box (scripts, models, venv for cv2/PIL); they need to be made configurable during integration.

## Grouped / batched primary inference

`run_grouped.sh` changes only the primary path. Decode remains independent per RTSP stream, but frames
are normalized to identical 640x640 NV12 VAMemory caps and collected into fixed groups before primary
inference:

```text
GROUP_SIZE camera decoders
  -> normalize caps
  -> gvastreammux
  -> one gvadetect batch
  -> gvastreamdemux
  -> per-camera tracking, face and secondary branches
```

Use a dynamic-batch detector or a static detector built for the exact group size. The batch-1
`vehicle_v11_static.xml` used by the baseline command is intentionally rejected as a documented input
for this path. `STREAMS` must be divisible by `GROUP_SIZE`, and `DET_BATCH` must equal `GROUP_SIZE`.

Example: five groups of four cameras, batch 4:

```bash
cd ~/chandana_optimization/cascade
env GROUP_SIZE=4 DET_BATCH=4 \
    DET_MODEL=/home/admin1/sentry_cv/models/traffic-v11/vehicle_yolo26n_fp16_batch4.xml \
    DET_PROC_FILE=$PWD/v11_model_proc.json DET_SHARED=1 CAP=10 \
    COUNT=0 NIREQ=8 QMAX=8 PRE=opencv ADA_DEV=NPU SCRFD_DEV=GPU ALIGN=1 \
    FIRE_DEV=GPU FIRE_FPS=2 FIRE_PROC_FILE=$PWD/fire_rgb_model_proc.json \
    FIRE_SCALE=1 FIRE_COUNT=1 SEC=1 FINT=43 \
    ./run_grouped.sh 20 150 faces
```

The repository's dynamic-batch detector can be used instead if the installed `gvadetect` version
successfully reshapes it from `batch-size=4`; the static batch-4 artifact removes that variable for the
first A/B test.

Print and inspect the generated graph before running it:

```bash
PRINT_ONLY=1 GROUP_SIZE=4 DET_BATCH=4 ./run_grouped.sh 20 150 faces
```

Mux timing is configurable through `MUX_SYNC_MODE`, `MUX_MAX_WAIT_NS`,
`MUX_PTS_TOLERANCE_NS`, and `MUX_MAX_QUEUE`. Defaults match the earlier grouped SentryCV experiment:
`pipeline`, 40 ms, 100 ms, and 2 respectively.

### Expected performance impact

Grouping is an A/B experiment, not a guaranteed speed-up. The baseline already shares one detector
request pool and reaches the full 200 primary FPS target with about 98% GPU compute use. Grouping can
reduce per-frame submission overhead and may improve throughput above the current workload or reduce
CPU use, but it also introduces PTS synchronization waits, fixed-size batch fill time, an extra
640x640 pre-mux scale, and group-level head-of-line blocking.

At the existing 10 FPS/camera plus 2 FPS/camera fire workload, the maximum remains 240 inferences/s,
so the useful comparisons are latency, CPU, memory, per-camera fairness, and headroom at a higher
primary cap. Compare the grouped run against `run_cascade.sh` with identical sources, duration,
models, thresholds and secondary settings. The earlier repository experiment with muxed live batching
was not retained because frame delivery/mux timing limited it, so the grouped path should remain
opt-in until it wins a controlled test.

## Open items for integration

- Publish results (now discarded in `fakesink`): gvametaconvert / gvametapublish or an appsink callback.
- Per-camera reconnect: a dropped camera does not come back yet (the other cameras keep running).
- Restart if the pipeline process exits (all cameras are in one process).
- Long soak test; fire/smoke and face output checks with the 9-class detector.
- Secondary step runs ~72 ms per frame (~98% busy at 13.4 frames/s).
