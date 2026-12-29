# DL Streamer Pipeline Technical Report

This document describes the measured native DL Streamer baseline implemented by `dlstreamer_pipeline/run_cascade.sh`.

## 1. Scope and status

The DL Streamer implementation provides:

- RTSP ingestion for 20 logical cameras;
- per-camera VA-API H.264/HEVC decode;
- GPU primary person/vehicle detection;
- DL Streamer metadata and tracking;
- GPU face detection on person regions;
- NPU face alignment and AdaFace embedding;
- GPU smoke/fire detection;
- NPU plate/OCR, body ReID, gait and scene analytics through a `gvapython` branch;
- FPS, CPU, GPU, NPU and memory instrumentation.


## 2. Libraries, SDKs and hardware interfaces

| Component | Use |
|---|---|
| Intel DL Streamer Pipeline Framework | `gvadetect`, `gvainference`, `gvaclassify`, `gvatrack`, `gvapython`, `gvafpscounter` |
| GStreamer | RTSP source graph, queues, tees, caps, rate limiting, decode orchestration and sinks |
| OpenVINO Runtime | Inference backend for DL Streamer elements; direct API in secondary analytics and model-build tools |
| OpenVINO Preprocessing API | Model input conversion, color/layout conversion and fused UINT8 input contracts |
| VA-API / GStreamer VA plugins | H.264/HEVC hardware decode, scaling, postprocessing and VA-memory surfaces |
| `gstgva` / `gvapython` | Access to inference regions, confidence, normalized rectangles, timestamps and frame data |
| Intel integrated GPU | Decode, primary detection, face detection and smoke/fire inference |
| Intel NPU | Face alignment/AdaFace and secondary analytics |
| NumPy | Tensor preparation, graph-building constants, validation and metrics |
| OpenCV | Secondary image processing, model checks and smoke/fire preprocessing |
| Pillow | Body-ReID resize in the reused secondary implementation |
| NNCF | Offline experimental primary-detector INT8 conversion; not used in the recorded FP16 run |

## 3. Measured baseline architecture

### 3.1 Visual graph

```mermaid
flowchart TB
    subgraph PROCESS["One gst-launch-1.0 process — 20 camera branches"]
        direction TB

        subgraph SOURCE["Repeated per camera"]
            direction LR
            RTSP["RTSP<br/>urisourcebin"] --> DEC["decodebin3<br/>VA-API decode"]
            DEC --> VP["vapostproc<br/>NV12 VAMemory"]
            VP --> RATE["videorate<br/>10 FPS"]
            RATE --> T0{"tee"}
        end

        subgraph PRIMARY["Primary zero-copy path"]
            direction LR
            T0 --> PQ["leaky queue"]
            PQ --> DET["gvadetect GPU<br/>shared model-instance-id<br/>VA-surface sharing"]
            DET --> TRACK["gvatrack"]
            TRACK --> TS{"secondary tee"}
            TS --> FDET["SCRFD gvadetect GPU<br/>person ROIs every 43 frames"]
            FDET --> FID["face_align + AdaFace<br/>gvaclassify NPU"]
            FID --> FPS["gvafpscounter"]
            FPS --> SINK1["fakesink"]
        end

        subgraph FIRE["Smoke/fire branch"]
            direction LR
            T0 --> FQ["2 FPS queue"]
            FQ --> FS["GPU scale 320×320"]
            FS --> FD["download/convert BGR"]
            FD --> FIREDET["gvadetect GPU"]
            FIREDET --> SINK2["fakesink"]
        end

        subgraph SECONDARY["Secondary Python/NPU branch"]
            direction LR
            TS --> SQ["1 FPS queue"]
            SQ --> STASH["gvapython Stash"]
            STASH --> SS["GPU scale 640×360 BGRx"]
            SS --> SP["gvapython Secondary<br/>0.7 FPS/camera"]
            SP --> NPU["plate/OCR, ReID,<br/>gait, scene on NPU"]
            NPU --> SINK3["fakesink"]
        end
    end
```

### 3.2 Primary data path

```text
urisourcebin
  → decodebin3
  → vapostproc
  → video/x-raw(memory:VAMemory),format=NV12
  → videorate drop-only=true
  → fixed frame-rate VAMemory caps
  → gvadetect
  → gvatrack
  → face cascade
  → gvafpscounter
  → fakesink
```

Each compressed stream retains its own decoder. The primary decoded frame remains in VA/GPU memory through `gvadetect`.


## 4. Exact baseline elements and properties

### 4.1 RTSP and decode

```text
urisourcebin uri=rtsp://127.0.0.1:8654/camNN
  ! decodebin3
  ! vapostproc
  ! video/x-raw(memory:VAMemory),format=NV12
  ! videorate drop-only=true
  ! video/x-raw(memory:VAMemory),framerate=10/1
```

The code does not call the VA-API C API directly. VA acceleration is selected through the GStreamer decoder and postprocessing elements plus `memory:VAMemory` caps.

### 4.2 Primary detection

```text
gvadetect
  model=vehicle_v11_static.xml
  model-proc=v11_model_proc.json
  device=GPU
  pre-process-backend=va-surface-sharing
  model-instance-id=det-shared
  nireq=6
  threshold=0.3
```

The model-proc contract uses:

- aspect-ratio resize;
- padding `[114,114,114]`;
- RGB;
- input range `[0,1]`;
- `yolo_v26` output conversion;
- class order `bus`, `car`, `minivan`, `motorcycle`, `rickshaw`, `truck`, `bicycle`, `person`, `others`.

The recorded command sets `NIREQ=8`, but primary inference reads `DET_NIREQ`. Because `DET_NIREQ` is unset, primary inference uses the script default `nireq=6`. `NIREQ=8` is applied to the face stages.

### 4.3 Tracking

```text
gvatrack tracking-type=zero-term-imageless
```

Tracking runs after primary detection and before face/secondary branches.

### 4.4 Face detection

```text
gvadetect
  model=scrfd_top1x_u8.xml
  model-proc=scrfd_top1_proc.json
  device=GPU
  pre-process-backend=va-surface-sharing
  nireq=8
  inference-region=roi-list
  object-class=person
  inference-interval=43
  threshold=0.55
  model-instance-id=scrfd1-shared
```

The model decodes SCRFD outputs internally and emits only the best face box per person crop as `[1,1,6]`.

### 4.5 Face alignment and embedding

```text
gvaclassify
  model=face_align_u8.xml
  device=NPU
  pre-process-backend=opencv
  nireq=8
  object-class=face
  model-instance-id=ada-shared
```

The fused model performs:

1. SCRFD landmark detection inside the expanded face crop;
2. similarity-transform estimation;
3. bilinear `GridSample` alignment to `112×112`;
4. AdaFace embedding generation.

### 4.6 Smoke/fire

```text
tee
  → queue leaky=downstream max-size-buffers=2
  → videorate drop-only=true max-rate=2
  → vapostproc add-borders=true
  → video/x-raw,format=BGRx,width=320,height=320
  → videoconvert
  → video/x-raw,format=BGR
  → gvadetect
       model=smoke_fire.xml
       model-proc=fire_rgb_model_proc.json
       device=GPU
       pre-process-backend=opencv
       threshold=0.35
       model-instance-id=fire-shared
  → gvafpscounter
  → fakesink
```

The fire model-proc uses `yolo_v8` conversion with `fire` and `smoke` labels.

### 4.7 Secondary branch

```text
tee
  → queue leaky=downstream max-size-buffers=2
  → videorate drop-only=true max-rate=1
  → gvapython class=Stash function=process
  → vapostproc
  → video/x-raw,format=BGRx,width=640,height=360
  → gvapython class=Secondary function=process
  → fakesink
```

`Stash.process(frame)` reads:

```python
frame.regions()
region.label()
region.confidence()
region.normalized_rect()
frame.buffer().pts
```

`Secondary.process(frame)` reads:

```python
frame.video_info()
with frame.data() as image:
    ...
```

It associates saved boxes with the resized frame using camera key and PTS, then calls the shared secondary implementation under one lock.

Seven of every ten 1-FPS secondary frames are processed, giving approximately 0.7 FPS per camera.

## 5. Baseline model inventory

Precision terms are used carefully:

- UINT8 input does not automatically mean INT8 weights.
- `nireq` is concurrency, not batch size.
- shared `model-instance-id` is not proof of batch execution.

| Function/model | Tensor contract and batch | Precision/quantization | Device and requests | Cadence |
|---|---|---|---|---|
| Primary `vehicle_v11_static.xml` | `[1,3,640,640]` → `[1,300,6]`; batch 1 | FP16 detector used in recorded run; not INT8 | GPU; `gvadetect`; VA-surface sharing; shared model ID; `nireq=6` | 10 FPS/camera |
| Smoke/fire `smoke_fire.xml` | `[1,3,320,320]` → `[1,6,2100]`; batch 1 | FP32 interface; graph contains 66 `FakeQuantize` nodes, indicating quantization | GPU; `gvadetect`; OpenCV preprocessing | 2 FPS/camera |
| Face detector `scrfd_top1x_u8.xml` | UINT8 `[1,3,320,320]` → `[1,1,6]`; batch 1 per ROI | UINT8 input with fused preprocessing and decode; source weight quantization is not proven by the name | GPU; `gvadetect`; `nireq=8` | Every 43rd eligible interval |
| `face_align_u8.xml` | One expanded face crop → 512-D embedding | Mixed fused graph with UINT8 input and INT8 AdaFace submodel | NPU; `gvaclassify`; `nireq=8` | Per emitted face |
| Plate detector | `[1,3,224,224]` → `[1,300,6]`; batch 1 | FP16-compressed constants; no `FakeQuantize` | NPU; synchronous | Every third processed secondary frame with vehicles |
| OCR | `[1,3,64,128]` → `[1,15,37]`; batch 1 | FP16-compressed constants; no `FakeQuantize` | NPU; synchronous | Per plate |
| TransReID INT8 | `[1,3,256,128]` → 384-D; batch 1 | INT8 graph with `FakeQuantize` | NPU; synchronous | Every third processed secondary frame with people |
| GaitBase INT8 | `[1,30,64,44]` → `[1,256,16]`, flattened 4,096-D | INT8 graph with `FakeQuantize` | NPU; synchronous | Temporal sequence-driven |
| SigLIP2 | `[1,3,224,224]` → 768-D; batch 1 | FP16-compressed weights; no `FakeQuantize` | NPU; synchronous | Every seventh processed secondary frame |

Face detection in the reused secondary is disabled because the dedicated DL Streamer face chain already performs face detection and embedding.

## 6. Exact baseline command

```bash
cd ~/chandana_optimization/cascade

env DET_MODEL=$PWD/models/vehicle_v11_static.xml \
    DET_PROC_FILE=$PWD/v11_model_proc.json \
    DET_SHARED=1 CAP=10 \
    COUNT=0 NIREQ=8 QMAX=8 PRE=opencv \
    ADA_DEV=NPU SCRFD_DEV=GPU ALIGN=1 \
    FIRE_DEV=GPU FIRE_FPS=2 \
    FIRE_PROC_FILE=$PWD/fire_rgb_model_proc.json \
    FIRE_SCALE=1 FIRE_COUNT=1 \
    SEC=1 FINT=43 \
    ./run_cascade.sh 20 150 faces
```

Print without running:

```bash
PRINT_ONLY=1 ./run_cascade.sh 20 150 faces
```

## 7. Recorded baseline results

The recorded workload used 20 logical cameras at 10 primary FPS/camera and 2 smoke/fire FPS/camera.

| Metric | Result |
|---|---:|
| Logical cameras | 20 |
| Primary target | 200 FPS |
| Primary achieved | 200 FPS |
| Smoke/fire achieved | 40 FPS |
| Combined achieved | 240 FPS |
| Estimated capacity ceiling | approximately 254 inferences/s |
| GPU compute | approximately 98% |
| Whole-system CPU | approximately 37% |
| Pipeline memory | approximately 1.9 GB |
| Secondary processing | approximately 13.4 frames/s |
| Secondary time | approximately 72 ms/frame |

After the gait-state cleanup in commit `a4cdaa7`, an eight-hour, 20-camera soak recorded:

- approximately 240 FPS;
- memory flat around 1.95 GB;
- no hang;
- removal of prior memory growth of approximately 6 MB/minute.

## 8. Production gaps

Before the measured DL Streamer baseline is production-ready:

1. Replace `fakesink` with `gvametaconvert`/`gvametapublish`, an appsink, or an application callback.
2. Add per-camera reconnect.
3. Add external process supervision and restart policy.
4. Move machine-specific paths into configuration.
5. Package the non-committed face and static detector artifacts reproducibly.
6. Capture model hashes and deployment configuration.
7. Validate output accuracy on labelled datasets.
8. Measure end-to-end result latency, not only FPS.
9. Test camera loss and timestamp jitter.

## 9. Code map

| File | Responsibility |
|---|---|
| [`dlstreamer_pipeline/run_cascade.sh`](../dlstreamer_pipeline/run_cascade.sh) | Measured per-camera-element/shared-model baseline |
| [`dlstreamer_pipeline/README.md`](../dlstreamer_pipeline/README.md) | Commands, recorded summary and integration notes |
| [`dlstreamer_pipeline/pipeline_2cameras.txt`](../dlstreamer_pipeline/pipeline_2cameras.txt) | Expanded two-camera baseline example |
| [`dlstreamer_pipeline/v11_model_proc.json`](../dlstreamer_pipeline/v11_model_proc.json) | Primary RGB preprocessing, labels and `yolo_v26` conversion |
| [`dlstreamer_pipeline/fire_rgb_model_proc.json`](../dlstreamer_pipeline/fire_rgb_model_proc.json) | Fire/smoke preprocessing and `yolo_v8` conversion |
| [`dlstreamer_pipeline/scrfd_top1_proc.json`](../dlstreamer_pipeline/scrfd_top1_proc.json) | Top-1 face output conversion |
| [`dlstreamer_pipeline/secondary_branch.py`](../dlstreamer_pipeline/secondary_branch.py) | `gvapython` entrypoint |
| [`dlstreamer_pipeline/sec_shared.py`](../dlstreamer_pipeline/sec_shared.py) | Shared secondary state, model set, counters and gait cleanup |
| [`dlstreamer_pipeline/tools/prepare_v11.py`](../dlstreamer_pipeline/tools/prepare_v11.py) | Static batch-1 primary conversion |
| [`dlstreamer_pipeline/tools/prepare_top1.py`](../dlstreamer_pipeline/tools/prepare_top1.py) | SCRFD top-1 fused decode |
| [`dlstreamer_pipeline/tools/prepare_align.py`](../dlstreamer_pipeline/tools/prepare_align.py) | Fused face landmarks, alignment and AdaFace |
| [`dlstreamer_pipeline/tools/quantize_det.py`](../dlstreamer_pipeline/tools/quantize_det.py) | Experimental NNCF INT8 primary conversion |
| [`dlstreamer_pipeline/tools/quantize_det2.py`](../dlstreamer_pipeline/tools/quantize_det2.py) | Experimental mixed INT8 with floating-point detection head |
| [`dlstreamer_pipeline/tools/gpu_busy.py`](../dlstreamer_pipeline/tools/gpu_busy.py) | GPU-engine utilization measurement |

## 10. Conclusion

The measured DL Streamer baseline is already efficient: it retains primary frames in VA memory, shares one primary detector request pool, reaches the full 200-FPS primary target, delivers 240 combined inferences/s, and uses approximately 1.9 GB pipeline memory.

