# Framework, SDK, Model and Results Comparison

This document provides the detailed information requested for both SentryCV implementations:

1. libraries and SDKs;
2. exact framework functions, methods, elements and commands;
3. models, tensor contracts, batch sizes, quantization and device placement;
4. recorded results.

The two approaches are:

- **SentryCV shared-memory/direct-OpenVINO:** grouped GStreamer ingest and VA decode workers write system-memory NV12 latest-frame slots; a central process performs direct OpenVINO inference.
- **End-to-end DL Streamer:** one GStreamer/DL Streamer graph owns RTSP ingestion, VA decode, primary inference, tracking, face stages, smoke/fire and the secondary branch.

For architecture diagrams, branch history, pros/cons and deployment recommendations, see [SentryCV Shared-Memory Pipeline vs End-to-End DL Streamer](sentrycv-vs-dlstreamer-architectures.md).

## 1. Libraries, SDKs and runtime dependencies

This section answers the requested framework inventory for both implementations. The repository identifies the packages and APIs but does **not** pin the deployed system-package versions. Exact target-machine versions must therefore be collected from the machine; they cannot be inferred reliably from the branch date or current upstream release.

### 1.1 Shared libraries and SDKs

| Component | How it is used in SentryCV direct OpenVINO | How it is used in end-to-end DL Streamer | Evidence/constraint |
|---|---|---|---|
| Intel DL Streamer Pipeline Framework | Supplies the configured environment, GStreamer analytics plugins and `gstgva` bindings; active primary/smoke inference bypasses `gvadetect` | Executes primary, fire/smoke, face detection, face classification, tracking, Python callbacks and FPS counters | Environment loaded from `/opt/intel/dlstreamer/scripts/setup_dls_env.sh` |
| OpenVINO Runtime | Direct Python API for primary, smoke/fire and every secondary model | Inference backend behind DL Streamer elements; direct OpenVINO remains inside reused secondary Python code and model-build tools | Imported as `openvino as ov` |
| OpenVINO Preprocessing API | NV12/BGR input contract, color conversion, type conversion, scaling and layout conversion | Used indirectly by DL Streamer and explicitly by model preparation/fused face models | `openvino.preprocess.PrePostProcessor` |
| GStreamer | RTSP ingestion, decode graph, queues, rate limiting, tees, caps and appsinks | Owns the complete multi-camera graph and hosts DL Streamer elements | Accessed through Python GI in SentryCV and `gst-launch-1.0` in the benchmark |
| GStreamer VA plugins / VA-API | Hardware H.264/HEVC decode and resize/postprocess | Hardware decode, resize and VA-surface retention into primary inference | `vah264dec`, `vah265dec`, `vapostproc`, `memory:VAMemory` |
| `gstgva` Python bindings | `VideoFrame` is imported for DL Streamer-result parsing in the optional backend | `gvapython` exposes DL Streamer frames and regions to `Stash` and `Secondary` | Preflight imports `from gstgva import VideoFrame` |
| Python GObject Introspection (`gi`) | Constructs and controls GStreamer pipelines from Python | Not used by the `gst-launch` benchmark itself, but present in the shared environment | System package; version not pinned |
| NumPy | Buffer views/copies, output decode, tensor preparation, embeddings and metrics | Used in `gvapython`, validation tools and the reused secondary implementation | `numpy>=1.26,<3` |
| OpenCV | NMS, resize, color conversion, face alignment, crops, tracking helpers and gait silhouettes | Fire preprocessing backend, reused secondary analytics, model checks and optional Python decode | `opencv-python-headless>=4.8,<5` |
| Pillow | Body-ReID crop resize | Same reused secondary implementation | `Pillow>=9.5` |
| NNCF | Not part of the active runtime | Offline experimental INT8 primary-detector conversion only; produced variants are not used by the recorded FP16 run | Imported only by `quantize_det.py` and `quantize_det2.py`; not pinned in runtime requirements |
| POSIX shared memory via Python `mmap` | Frame transport between ingest and inference processes | Not used on the primary DL Streamer path | `/dev/shm` files plus `mmap`, `struct`, `os.open`, `os.ftruncate` |
| Intel GPU driver/runtime | VA decode and OpenVINO GPU inference | VA decode, VA-surface sharing and OpenVINO GPU inference through DL Streamer | Render node `/dev/dri/renderD128` |
| Intel NPU driver/runtime | All secondary models | Face classifier plus shared secondary models | Accelerator node `/dev/accel/accel0` |
| MediaMTX and FFmpeg publishers | Provide the ten RTSP paths consumed as 20 logical cameras | Same benchmark input service | Supporting infrastructure, not an inference SDK |

### 1.2 Python dependencies explicitly constrained by the repository

```text
numpy>=1.26,<3
opencv-python-headless>=4.8,<5
Pillow>=9.5
```

OpenVINO, DL Streamer, GStreamer, Python GI, VA plugins, `gstgva`, and the Intel NPU driver are provided as system packages. Their versions are not constrained in `requirements.txt`.

### 1.3 Hardware and operating assumptions

The recorded tests were performed on an Intel Core Ultra 9 285H system with:

- Intel integrated GPU used for VA decode and primary/smoke inference;
- Intel NPU used for secondary models and, in the DL Streamer graph, face classification;
- 16 logical CPU cores according to the runtime CPU normalization;
- `/dev/dri/renderD128` available;
- `/dev/accel/accel0` available;
- ten MediaMTX publishers exposed as twenty logical consumers;
- mixed H.264/HEVC inputs at 720p, 1080p and 1440p.

The installation documentation supports Ubuntu 22.04 and 24.04 package repositories, but the actual deployed OS and exact kernel/package versions are not recorded in a machine-readable manifest in this repository.

### 1.4 Commands to capture authoritative deployed versions

Run these commands on the target machine and attach the output when sharing the report:

```bash
. /opt/intel/dlstreamer/scripts/setup_dls_env.sh
gst-launch-1.0 --version
gst-inspect-1.0 --version
gst-inspect-1.0 gvadetect
gst-inspect-1.0 gvastreammux
gst-inspect-1.0 vapostproc
python3 -c 'import openvino as ov; print("OpenVINO", ov.__version__); print("devices", ov.Core().available_devices)'
python3 -c 'import cv2, numpy, PIL; print("OpenCV", cv2.__version__); print("NumPy", numpy.__version__); print("Pillow", PIL.__version__)'
vainfo
uname -a
dpkg-query -W | grep -E 'intel-dlstreamer|openvino|gstreamer|libva|level-zero|npu'
```

The `gst-inspect-1.0 gvadetect` output is especially important because supported properties and defaults can vary by DL Streamer release.

## 2. Exact framework calls, elements and commands

### 2.1 SentryCV shared-memory/direct-OpenVINO implementation

#### Startup and validation commands

Preflight:

```bash
bash edge_app/preflight.sh
```

The preflight performs the following checks:

- verifies `/opt/intel/dlstreamer/scripts/setup_dls_env.sh`;
- verifies `/dev/dri/renderD128` and `/dev/accel/accel0`;
- calls `gst-inspect-1.0` for `urisourcebin`, `decodebin3`, `vapostproc`, `vah264dec`, `vah265dec`, `videoconvert`, `capssetter`, `gvastreammux`, `gvadetect`, `gvastreamdemux`, and `appsink`;
- imports `cv2`, `gi`, `numpy`, `openvino`, and `gstgva.VideoFrame`;
- queries `ov.Core().available_devices` and asserts an NPU device;
- checks the model files.

Runtime start:

```bash
bash edge_app/run.sh
```

The launcher ultimately executes:

```bash
.venv/bin/python -m edge_app.supervisor --config edge_app/config.json
```

The supervisor starts four ingest workers:

```bash
python -m edge_app.main \
  --config edge_app/config.json \
  --worker-id GROUP_ID \
  --camera-ids COMMA_SEPARATED_CAMERA_IDS \
  --no-config-reload
```

It separately starts central inference:

```bash
python -m edge_app.direct_inference --config edge_app/config.json
```

#### GStreamer and VA-API elements

The application constructs the graph with:

```python
Gst.parse_launch(grouped_pipeline_description(...))
```

For every camera, the active primary branch is functionally:

```text
urisourcebin uri=<rtsp-url> buffer-size=4096
  ! decodebin3
  ! vapostproc
  ! video/x-raw(memory:VAMemory),format=NV12
  ! tee
  ! queue max-size-buffers=2 leaky=downstream
  ! videorate drop-only=true
  ! video/x-raw(memory:VAMemory),format=NV12,framerate=10/1
  ! vapostproc add-borders=true scale-method=fast
  ! video/x-raw,format=NV12,width=640,height=640,framerate=10/1
  ! capssetter replace=true join=false
  ! appsink emit-signals=true max-buffers=1 drop=true sync=false
```

The smoke/fire branch uses the same structure at `320×320` and `2 FPS`.

Decoder ranking is forced with:

```text
vah264dec:MAX,vah265dec:MAX,avdec_h264:NONE,avdec_h265:NONE
```

The application does not call the VA-API C API directly. VA-API usage is expressed through:

- `vah264dec` / `vah265dec` selection;
- `vapostproc`;
- `video/x-raw(memory:VAMemory)` caps;
- transition to ordinary `video/x-raw` before appsink.

Relevant GStreamer methods and callbacks:

| API | Use |
|---|---|
| `Gst.parse_launch(...)` | Parse the generated graph |
| `pipeline.get_by_name(...)` | Resolve source and appsink elements |
| `source.connect("source-setup", ...)` | Apply RTSP latency/drop properties |
| `appsink.connect("new-sample", ...)` | Receive selected frames or DL Streamer results |
| `sink.emit("pull-sample")` | Pull the current sample |
| `sample.get_caps()` / `caps.get_structure(0)` | Read width, height and format |
| `sample.get_buffer()` | Obtain the GStreamer buffer |
| `buffer.map(Gst.MapFlags.READ)` | Map system-memory NV12/BGR bytes |
| `buffer.unmap(...)` | Release the map |
| `pipeline.set_state(Gst.State.PLAYING)` | Start graph execution |
| `bus.timed_pop_filtered(...)` | Poll `ERROR` and `EOS` messages |
| `pipeline.set_state(Gst.State.NULL)` | Stop and release the graph |

#### Shared-memory methods

Producer path:

```text
os.open(path, O_CREAT | O_RDWR, 0600)
os.ftruncate(fd, header + payload size)
mmap.mmap(..., ACCESS_WRITE)
struct.pack_into(...)                    # odd sequence: write in progress
numpy.copyto(shared_payload, frame)
struct.pack_into(...)                    # even sequence: complete
```

Consumer path:

```text
os.open(path, O_RDONLY)
mmap.mmap(..., ACCESS_READ)
read first sequence
copy payload with ndarray.copy()
read second sequence
accept only if both even sequences match
```

This is a latest-frame transport, not a FIFO queue.

#### Direct OpenVINO primary and smoke calls

Model setup uses:

```python
core = ov.Core()
model = core.read_model(path)
model.reshape({model.input(0): [1, 3, height, width]})
preprocessor = PrePostProcessor(model)
```

The input preprocessing contract is built with:

```python
preprocessor.input().tensor().set_element_type(ov.Type.u8)
preprocessor.input().tensor().set_layout(ov.Layout("NHWC"))
preprocessor.input().tensor().set_color_format(ColorFormat.NV12_SINGLE_PLANE)
preprocessor.input().tensor().set_spatial_static_shape(height, width)
preprocessor.input().preprocess().convert_color(ColorFormat.RGB)
preprocessor.input().preprocess().convert_element_type(ov.Type.f32)
preprocessor.input().preprocess().scale(255.0)
preprocessor.input().model().set_layout(ov.Layout("NCHW"))
```

Compilation uses:

```python
core.compile_model(preprocessor.build(), "GPU", {
    "PERFORMANCE_HINT": "THROUGHPUT",
    "PERFORMANCE_HINT_NUM_REQUESTS": "4",   # primary; smoke uses 1
    "GPU_QUEUE_THROTTLE": "MEDIUM",
})
```

Asynchronous execution uses:

```python
queue = ov.AsyncInferQueue(compiled_model, nireq)
queue.set_callback(completion_callback)
queue.start_async({input_port: frame[np.newaxis, ...]}, userdata=...)
request.get_output_tensor().data
queue.wait_all()
```

Primary output is reshaped to rows of six values:

```text
x1, y1, x2, y2, score, class_id
```

It applies confidence `0.30` and the custom class order:

```text
bus, car, minivan, motorcycle, rickshaw, truck, bicycle, person, others
```

Smoke/fire postprocessing uses NumPy to decode `[1,6,2100]`, confidence `0.35`, coordinate conversion, clipping, and class-aware:

```python
cv2.dnn.NMSBoxes(boxes, scores, 0.35, 0.70)
```

#### Direct OpenVINO secondary calls

All active secondary models are compiled once in one shared secondary worker. An OpenVINO cache is enabled with:

```python
core.set_property({"CACHE_DIR": cache_dir})
```

Plate detection:

```python
plate_model = core.read_model(plate_model_path)
ppp = PrePostProcessor(plate_model)
ppp.input().tensor().set_element_type(Type.u8).set_layout(Layout("NHWC")).set_color_format(ColorFormat.BGR)
ppp.input().model().set_layout(Layout("NCHW"))
ppp.input().preprocess().convert_element_type(Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
plate = core.compile_model(ppp.build(), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
plate([canvas[None]])
```

OCR:

```python
ocr = core.compile_model(core.read_model(ocr_model_path), "NPU", {"PERFORMANCE_HINT": "LATENCY"})
ocr([float32_nchw_rgb_tensor])
```

OCR applies softmax, removes the blank `_` token, computes geometric-mean character confidence, and accepts only configured Indian registration/Bharat-series patterns.

Face analytics:

- `OpenVINOFaceExtractor` calls `shared_core().read_model(...)` and `compile_model(...)` for SCRFD and AdaFace.
- SCRFD receives a letterboxed `320×320` crop and returns nine score/box/landmark tensors.
- NumPy decodes strides `8`, `16`, and `32` and performs NMS.
- `cv2.estimateAffinePartial2D(..., method=cv2.LMEDS)` and `cv2.warpAffine(..., (112,112))` align the face.
- AdaFace is invoked synchronously and its 512-D output is L2-normalized.

Body ReID:

```python
core.compile_model(core.read_model(transreid_path), "NPU")
compiled([prepared_1x3x256x128_tensor])
```

Preparation uses BGR→RGB, Pillow bilinear resize, normalization to `[-1,1]`, NCHW layout, followed by 384-D L2 normalization.

Gait:

```python
core.compile_model(core.read_model(gaitbase_path), "NPU")
compiled([sequence_1x30x64x44])
```

Silhouettes are generated with OpenCV MOG2 background subtraction, morphology, OpenGait-style centering, and temporal sampling. Output `[1,256,16]` is flattened and L2-normalized to 4,096 dimensions.

Scene embedding:

```python
model = core.read_model(siglip_path)
model.reshape({model.input(0): [1, 3, 224, 224]})
PrePostProcessor(... BGR u8 NHWC → RGB f32 NCHW → mean 127.5 → scale 127.5)
core.compile_model(model, "NPU")
compiled([resized_image])
```

The 768-D output is L2-normalized.

### 2.2 End-to-end DL Streamer implementation

#### Exact recorded benchmark command

```bash
cd ~/chandana_optimization/cascade
env DET_MODEL=$PWD/models/vehicle_v11_static.xml \
    DET_PROC_FILE=$PWD/v11_model_proc.json \
    DET_SHARED=1 CAP=10 COUNT=0 NIREQ=8 QMAX=8 PRE=opencv \
    ADA_DEV=NPU SCRFD_DEV=GPU ALIGN=1 \
    FIRE_DEV=GPU FIRE_FPS=2 \
    FIRE_PROC_FILE=$PWD/fire_rgb_model_proc.json \
    FIRE_SCALE=1 FIRE_COUNT=1 SEC=1 FINT=43 \
    ./run_cascade.sh 20 150 faces
```

`PRINT_ONLY=1` prints the generated `gst-launch-1.0` command without executing it.

The script executes the generated graph with:

```bash
timeout -s INT -k 15 "$SECS" gst-launch-1.0 -e $P
```

#### Exact GStreamer/DL Streamer element chain

Per-camera source and decode:

```text
urisourcebin uri=rtsp://127.0.0.1:8654/camNN
  ! decodebin3
  ! vapostproc
  ! video/x-raw(memory:VAMemory),format=NV12
  ! videorate drop-only=true
  ! video/x-raw(memory:VAMemory),framerate=10/1
```

Primary detection:

```text
queue leaky=downstream max-size-buffers=4
  ! gvadetect
      model=vehicle_v11_static.xml
      model-proc=v11_model_proc.json
      device=GPU
      pre-process-backend=va-surface-sharing
      model-instance-id=det-shared
      nireq=6
      threshold=0.3
  ! queue max-size-buffers=8 max-size-bytes=0 max-size-time=0
```

The run command sets `NIREQ=8`, but primary detection reads `DET_NIREQ`; because `DET_NIREQ` is not set in the documented command, the primary detector uses its script default of **6 inference requests**. `NIREQ=8` is applied to face-stage options.

The primary model-proc contract is:

- aspect-ratio resize;
- padding value `[114,114,114]`;
- range `[0,1]`;
- RGB color;
- `yolo_v26` converter;
- nine custom classes.

Tracking:

```text
gvatrack tracking-type=zero-term-imageless
```

Face detection on person ROIs:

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

The face model-proc uses aspect-ratio resize, zero padding, a `yolo_v26` converter, and the label `face`.

Face alignment and embedding:

```text
gvaclassify
  model=face_align_u8.xml
  device=NPU
  pre-process-backend=opencv
  nireq=8
  object-class=face
  model-instance-id=ada-shared
```

Smoke/fire branch:

```text
tee
  ! queue leaky=downstream max-size-buffers=2
  ! videorate drop-only=true max-rate=2
  ! vapostproc add-borders=true
  ! video/x-raw,format=BGRx,width=320,height=320
  ! videoconvert
  ! video/x-raw,format=BGR
  ! gvadetect
      model=smoke_fire.xml
      model-proc=fire_rgb_model_proc.json
      device=GPU
      pre-process-backend=opencv
      threshold=0.35
      model-instance-id=fire-shared
  ! gvafpscounter interval=10
  ! fakesink sync=false async=false
```

The fire model-proc uses aspect-ratio resize, `[114,114,114]` padding, `[0,1]` range, RGB color, the `yolo_v8` converter, and labels `fire` and `smoke`.

Secondary branch:

```text
tee
  ! queue leaky=downstream max-size-buffers=2
  ! videorate drop-only=true max-rate=1
  ! gvapython module=secondary_branch.py class=Stash function=process
  ! vapostproc
  ! video/x-raw,format=BGRx,width=640,height=360
  ! gvapython module=secondary_branch.py class=Secondary function=process
  ! fakesink sync=false async=false
```

`Stash.process(frame)` calls:

```python
frame.regions()
region.label()
region.confidence()
region.normalized_rect()
```

and associates boxes with `frame.buffer().pts`.

`Secondary.process(frame)` calls `frame.video_info()` and enters `with frame.data() as image:` to obtain the BGRx pixels. It creates the same `DetectionResult` used by SentryCV and calls:

```python
SecondaryPipeline._process(result)
```

under one process-wide lock. `_prune_gait()` removes buffers for expired tracks after each processed item.

#### DL Streamer performance instrumentation commands

| Command/API | Measurement |
|---|---|
| `gvafpscounter interval=10` | Per-stream and total completed buffers |
| `ps -C gst-launch-1.0 -o pcpu=` | Pipeline CPU consumption |
| `/proc/stat` delta | Whole-system CPU |
| `free -m` | System memory |
| `ps -C gst-launch-1.0 -o rss=` | Pipeline RSS |
| `/sys/class/accel/accel0/device/npu_busy_time_us` delta | NPU busy percentage |
| `tools/gpu_busy.py PID 20` | GPU engine busy percentage from i915/xe counters |
| `GST_TRACERS=latency(flags=element)` | Optional element latency tracing |

## 3. Model inventory, batches, quantization and device placement

### 3.1 Precision terminology used in this report

- **Runtime input type** is the type accepted at the compiled model boundary, such as UINT8 or FP32.
- **Weight storage precision** describes constants stored as FP16-compressed or FP32 values in an OpenVINO IR.
- **INT8 quantization** is reported only when the artifact name and/or OpenVINO graph contains quantization operations such as `FakeQuantize`.
- A model named `*_u8.xml` has a UINT8 input contract; that name alone does **not** prove INT8-quantized weights.
- `nireq`/asynchronous request count is concurrency, not neural-network batch size.
- `model-instance-id` sharing is model/request-pool sharing, not proof of batch-N execution.

### 3.2 SentryCV direct-OpenVINO model inventory

| Function/model | Runtime tensor contract | Runtime batch | Precision/quantization evidence | Device and concurrency | Cadence |
|---|---|---:|---|---|---|
| Primary custom nine-class YOLO — `vehicle_yolo26n_fp16_dynamic.xml` | Input declared `[?,3,640,640]`, reshaped to `[1,3,640,640]`; output `[1,300,6]` with embedded NMS | 1 | FP32 input/output interface with FP16-compressed weights; no `FakeQuantize`; not INT8 | GPU; one compiled model; four global `AsyncInferQueue` requests; throughput hint; queue throttle `MEDIUM` | 10 FPS/camera, 200 FPS target |
| Smoke/fire YOLOv8 — `smoke_fire.xml` | `[1,3,320,320]` → `[1,6,2100]` | 1 | FP32 interface; graph contains 66 `FakeQuantize` nodes, indicating an INT8-quantized graph; actual execution kernels remain plugin/device dependent | GPU; one async request; throughput hint | 2 FPS/camera, 40 FPS target |
| Plate detector — `license_plate.xml` | `[1,3,224,224]` → `[1,300,6]` | 1 | FP32 interface with FP16-compressed constants; no `FakeQuantize`; not identified as INT8 | NPU; synchronous call in one secondary worker; latency hint | Every third admitted secondary frame when vehicles exist |
| OCR — `ocr.xml` | `[1,3,64,128]` → `[1,15,37]` | 1 | FP32 interface with FP16-compressed constants; no `FakeQuantize`; not identified as INT8 | NPU; synchronous; latency hint | Every detected plate |
| SCRFD-500M face detector — `scrfd_500m.onnx` | Dynamic source model; runtime uses `320×320`; nine score/box/landmark outputs | 1 | Repository contains a Git-LFS pointer to a 2,524,817-byte ONNX artifact; pointer alone does not prove weight quantization, so precision is recorded as unverified/likely floating-point source | NPU in committed config; synchronous | Every third admitted secondary frame when people exist |
| AdaFace IR101 — `adaface_ir101_int8.xml` | `[1,3,112,112]` → `[1,512]` | 1 | INT8-quantized graph; FP32 interface; 103 `FakeQuantize` nodes | NPU; synchronous | Per qualifying/aligned face |
| TransReID SSL — `transreid_ssl_int8.xml` | `[1,3,256,128]` → `[1,384]` | 1 | INT8-quantized graph; FP32 interface; 128 `FakeQuantize` nodes | NPU; synchronous | Every third admitted secondary frame when people exist |
| GaitBase — `gaitbase_int8.xml` | `[1,30,64,44]` → `[1,256,16]`, flattened to 4,096-D | 1 sequence | INT8-quantized graph; FP32 interface; 19 `FakeQuantize` nodes | NPU; synchronous | After at least 20 valid moving silhouettes, resampled to 30 |
| SigLIP2 base patch16-224 — `siglip2-base-patch16-224.xml` | Dynamic IR reshaped to `[1,3,224,224]` → `[1,768]` | 1 | FP32 interface with FP16-compressed weights; no `FakeQuantize`; not INT8 | NPU; synchronous | Every seventh admitted secondary frame, staggered per camera |

All primary and smoke input frames arrive at the OpenVINO preprocessing boundary as UINT8 single-plane NV12. OpenVINO converts them to RGB FP32, divides by 255, and converts NHWC to NCHW on the GPU graph.

### 3.3 End-to-end DL Streamer model inventory

| Function/model | Runtime tensor/batch | Precision/quantization evidence | Device and DL Streamer settings | Cadence |
|---|---|---|---|---|
| Primary `vehicle_v11_static.xml` | Static `[1,3,640,640]`; effective batch 1 because documented command does not set `DET_BATCH` | Built from the FP16 dynamic detector; README explicitly identifies the recorded run as FP16; `prepare_v11.py` fixes shape and calls `ov.save_model(..., compress_to_fp16=False)`; experimental INT8 variants are not used | GPU; `gvadetect`; `va-surface-sharing`; shared `model-instance-id=det-shared`; `nireq=6`; threshold 0.30 | 10 FPS/camera |
| Smoke/fire `smoke_fire.xml` | `[1,3,320,320]`; batch 1 | Same 66-`FakeQuantize` quantized graph used by SentryCV; FP32 model interface | GPU; `gvadetect`; OpenCV preprocessing; shared `model-instance-id=fire-shared`; plugin-default request count because no fire `nireq` is specified | 2 FPS/camera |
| `scrfd_top1x_u8.xml` | Static `[1,3,320,320]`; outputs one `[1,1,6]` best-face row per person crop; batch 1 | UINT8 NCHW input with fused convert/reverse-channel/mean/scale and in-model box decode; UINT8 input is not proof of INT8 weights; derived from SCRFD ONNX | GPU; `gvadetect`; VA-surface sharing; `nireq=8`; ROI list restricted to `person`; threshold 0.55; shared model ID | Every 43rd eligible person ROI/frame interval |
| `face_align_u8.xml` | One expanded face crop at a time; default crop build 192×192; outputs 512-D AdaFace vector; batch 1 | Mixed fused graph: UINT8 input, floating-point SCRFD landmark/alignment operations, and the INT8 AdaFace submodel | NPU; `gvaclassify`; OpenCV preprocessing; `nireq=8`; `object-class=face`; shared model ID | Every face emitted by preceding face detector |
| Plate detector | `[1,3,224,224]`; batch 1 | Same FP16-compressed/non-INT8 artifact as SentryCV | NPU through reused direct OpenVINO secondary | Every third processed secondary frame with vehicles |
| OCR | `[1,3,64,128]`; batch 1 | Same FP16-compressed/non-INT8 artifact | NPU through reused secondary | Per plate |
| TransReID | `[1,3,256,128]`; batch 1 | Same INT8 artifact | NPU through reused secondary | Every third processed secondary frame with people |
| GaitBase | `[1,30,64,44]`; one sequence | Same INT8 artifact | NPU through reused secondary | Temporal sequence-driven |
| SigLIP2 | `[1,3,224,224]`; batch 1 | Same FP16-compressed/non-INT8 artifact | NPU through reused secondary | Every seventh processed secondary frame |

Face detection inside the reused secondary is disabled in the DL Streamer configuration to avoid duplicating the dedicated `gvadetect` + `gvaclassify` face chain.

### 3.4 Offline model preparation commands and methods

Static primary model:

```bash
python3 dlstreamer_pipeline/tools/prepare_v11.py \
  models/traffic-v11/vehicle_yolo26n_fp16_dynamic.xml \
  /path/to/vehicle_v11_static.xml
```

Methods used:

```python
ov.Core().read_model(...)
model.reshape({model.input(0): [1,3,640,640]})
ov.save_model(model, out, compress_to_fp16=False)
```

Top-1 SCRFD model:

```bash
python3 dlstreamer_pipeline/tools/prepare_top1.py MODELS_DIR OUT_DIR
```

It uses OpenVINO opset operations including `reshape`, `concat`, `topk`, `gather`, and `unsqueeze`, fuses UINT8 preprocessing, and verifies the fused output against NumPy decode.

Fused expanded face detector and alignment/AdaFace model:

```bash
python3 dlstreamer_pipeline/tools/prepare_align.py \
  MODELS_DIR OUT_DIR 192 1.6 "" 0
```

It uses OpenVINO opset graph construction, SCRFD landmark decode, least-squares similarity transformation, `GridSample`, and the AdaFace graph. It self-checks embedding cosine similarity against the NumPy/OpenCV implementation and expects cosine greater than `0.98`.

Experimental primary INT8 conversion—not used by the recorded FP16 pipeline:

```bash
python3 dlstreamer_pipeline/tools/quantize_det.py \
  FP16.xml OUT_INT8.xml CLIP [CLIP ...]
```

- 300 calibration frames;
- RGB `[0,1]`, centered letterbox to `640×640`, fill 114;
- `nncf.quantize(..., preset=nncf.QuantizationPreset.MIXED)`.

Second experimental variant:

```bash
python3 dlstreamer_pipeline/tools/quantize_det2.py \
  FP16.xml OUT.xml CLIP [CLIP ...]
```

- 600 calibration frames;
- mixed quantization;
- full bias correction;
- highest-numbered Ultralytics detection-head block excluded from quantization and retained in floating point.

## 4. Results obtained

### 4.1 Test workload and interpretation rules

The recorded workload used ten unique RTSP publishers twice, creating twenty logical camera consumers. Inputs included:

- H.264 and HEVC;
- approximately 25 FPS source streams;
- 1280×720, 1920×1080, and 2560×1440 resolutions.

Primary and smoke FPS count completed frame inferences, not detected objects. Secondary product rates depend on visible content. Ten logical cameras duplicate the other ten sources, so object counts are not unique real-world counts.

No labelled evaluation dataset was used. The results establish runtime function, tensor handling, placement, scheduling, throughput and health; they do **not** establish precision, recall, mAP, false-positive rate, recognition accuracy, or biometric matching quality.

### 4.2 SentryCV direct-OpenVINO final snapshot

Snapshot recorded at `2026-10-27T23:14:19+05:30`:

| Metric | Result |
|---|---:|
| Service state | Active/running |
| Service restarts | 0 |
| Configured/active publishers | 10 / 10 |
| Logical camera consumers | 20 |
| Ingest worker processes | 4 |
| Central inference | Running |
| Primary target | 200 FPS |
| Primary achieved | 191.5 FPS |
| Smoke/fire target | 40 FPS |
| Smoke/fire achieved | 40.0 FPS |
| Combined achieved | 231.5 FPS |
| Average primary latency | 17.530 ms |
| Primary p95 latency | 28.835 ms |
| Smoke/fire detections | 11.9/s |
| Fire detections | 0.6/s |
| Smoke detections | 11.3/s |
| Secondary admitted/processed | 13.2 FPS |
| Secondary queue | 4/32 waiting, one active at sample time |
| Secondary dropped | 0 |
| Secondary failures | 0 |
| Recent errors/disconnects | 0 / 0 |

Cumulative products since the most recent central-inference start:

| Product | Total | Rolling rate at snapshot |
|---|---:|---:|
| Primary frame inferences | 258,705 | 191.5/s derived |
| Smoke/fire frame inferences | 54,354 | 40.0/s |
| Smoke/fire detections | 14,524 | 11.9/s |
| Fire detections | 2,132 | 0.6/s |
| Smoke detections | 12,392 | 11.3/s |
| Secondary frames | 18,220 | 13.2/s |
| Plate detections | 18,494 | 13.0/s |
| Accepted Indian ANPR strings | 0 | 0.0/s |
| Face embeddings | 207 | 0.2/s |
| Body-ReID embeddings | 26,126 | 17.6/s |
| Gait embeddings | 70 | 0.0/s in the ten-second snapshot window |
| Scene embeddings | 2,599 | 2.0/s |

Resource snapshot and ranges:

| Resource | Snapshot | Observed range |
|---|---:|---:|
| System CPU | 34.3% | approximately 29–40% |
| SentryCV CPU | 24.1%, 3.86 cores | approximately 3.8–4.2 cores |
| Central inference CPU | 18.2%, 2.91 cores | workload-dependent |
| Ingest CPU | 6.1%, 0.97 cores | workload-dependent |
| System memory | 10.24 GiB, 33.2% | approximately 31–33% |
| SentryCV RSS/cgroup | 3.69 GiB | approximately 3.2–3.7 GiB |
| iGPU compute | 87.85% | commonly 88–99% |
| iGPU decode | 21.63% | commonly 21–23% |
| NPU busy | 10.85% | bursty, approximately 10–78% observed |

Additional recorded tests:

- current-runtime measurements showed approximately 228–231 combined FPS across multiple samples;
- primary latency was generally 17–20 ms average and 27–31 ms p95;
- admitted NV12→BGR conversion averaged approximately 0.25–0.31 ms;
- a complete secondary work item averaged approximately 44–47 ms;
- an isolated primary-model benchmark exceeded 300 FPS;
- RGB versus BGR A/B testing on 30 live frames improved detection count by 14.3% and confidence sum by 19.7% with RGB;
- OpenVINO reported `CPU`, `GPU`, and `NPU` devices;
- all secondary models compiled and warmed on the NPU;
- 20-consumer mixed H.264/HEVC VA decode passed;
- service health ended with zero restarts and zero recent pipeline errors.

Interpretation:

- the GPU compute engine, not decode, was the limiting resource;
- smoke/fire reached its full target;
- primary delivery remained slightly below the theoretical 200 FPS because source selection and scheduling were asynchronous;
- zero accepted ANPR strings reflected the footage and strict Indian-format filter, not model initialization failure;
- the zero instantaneous gait rate in the snapshot did not mean inactivity because 70 gait products had accumulated.

### 4.3 End-to-end DL Streamer recorded results

| Metric | Recorded result |
|---|---:|
| Logical cameras | 20 |
| Primary cadence | 10 FPS/camera |
| Primary achieved | 200 FPS |
| Smoke/fire achieved | 40 FPS |
| Combined achieved | 240 FPS |
| Estimated capacity ceiling | approximately 254 inferences/s |
| GPU compute | approximately 98% |
| Whole-system CPU | approximately 37% |
| Pipeline memory | approximately 1.9 GB |
| Secondary processing | approximately 13.4 frames/s |
| Secondary time | approximately 72 ms/frame |

Commit `a4cdaa7` additionally records:

- an eight-hour, 20-camera soak;
- approximately 240 FPS throughout;
- memory flat around 1.95 GB after gait-state pruning;
- no hang;
- the removed leak had previously grown at approximately 6 MB/minute.

What the current DL Streamer evidence does **not** provide:

- primary or smoke detection counts from a final integrated result sink;
- end-to-end inference latency or p95 latency;
- plate/face/ReID/gait/scene cumulative product counts for the 240-FPS run;
- mAP, precision, recall, OCR accuracy, ReID accuracy, or biometric accuracy;
- a controlled run showing whether true cross-stream batch-N inference improves the result;
- production reconnect/restart behavior;
- published analytics output, because the benchmark ends in `fakesink`.

### 4.4 Direct comparison of recorded results

| Metric | SentryCV direct OpenVINO | End-to-end DL Streamer | Difference/qualification |
|---|---:|---:|---|
| Primary FPS | 191.5 | 200 | DL Streamer +8.5 FPS |
| Smoke/fire FPS | 40.0 | 40 | Equal target delivery |
| Combined FPS | 231.5 | 240 | DL Streamer approximately 3.7% higher |
| Secondary FPS | 13.2 | approximately 13.4 | Similar, but average work mix may differ |
| Application/pipeline memory | 3.2–3.7 GiB | 1.9–1.95 GB | DL Streamer materially lower in recorded runs |
| System CPU | 29–40% | approximately 37% | Overlapping range |
| GPU compute | 88–99% | approximately 98% | Both GPU-limited |
| Primary latency | 17.53 ms average, 28.835 ms p95 | Not reported | Cannot compare |
| Result integration | Dashboard/metrics integrated | `fakesink`/logs | Not functionally equivalent output paths |
| Soak evidence | Healthy final service snapshot | Eight-hour flat-memory soak | Different health tests |

Because result publication and some analytics behavior differ, this table is a throughput/resource comparison rather than a full production-equivalence benchmark.

## 5. Shareable reproduction checklist

For an externally defensible comparison, collect the following from the same machine and test window:

1. SDK and driver versions using the commands in section 14.4.
2. Git commit, worktree status and SHA-256 checksums of every model `.xml`, `.bin`, and `.onnx` file.
3. Full generated DL Streamer graph using `PRINT_ONLY=1`.
4. Effective `edge_app/config.json` for the direct path.
5. `gst-inspect-1.0` property dumps for every used `gva*` and VA element.
6. OpenVINO compiled-model properties, including execution devices, number of streams and queue throttle.
7. Equal source URLs, duration, warm-up, cadences, confidence thresholds and model-proc files.
8. Completed-inference FPS separately from detection/product FPS.
9. Average, p95 and p99 end-to-end latency from source timestamp to published result.
10. GPU compute/decode, NPU busy, CPU, RSS and system-memory measurements.
11. Per-camera FPS distribution, reconnect behavior and failure-injection results.
12. A labelled accuracy set for primary, fire/smoke, plate/OCR and face stages.
13. Result publication enabled in both implementations so the compared endpoints are equivalent.
14. A long soak with memory slopes and restart counts.
