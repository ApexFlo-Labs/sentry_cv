# SentryCV Shared-Memory Pipeline vs End-to-End DL Streamer

This document consolidates the repository investigation and architecture discussion for:

- `origin/SentryCV_Pipeline`
- `origin/dlstreamer-pipeline`

It explains where DL Streamer participates, how the two runtime designs move frames, their measured performance, their operational trade-offs, and how DL Streamer group ingestion can be used in a production-oriented hybrid design.

## 1. Executive summary

The two branches do **not** contain two mutually exclusive replacements of the main application.

`origin/SentryCV_Pipeline` is the direct parent of `origin/dlstreamer-pipeline`. The DL Streamer branch keeps the entire SentryCV application unchanged and adds a separate `dlstreamer_pipeline/` implementation.

The repository therefore contains two runnable architectures:

1. **SentryCV shared-memory architecture**
   - RTSP ingestion and VA-API decoding run in grouped GStreamer workers.
   - Selected system-memory NV12 frames are placed in `/dev/shm` latest-frame slots.
   - A separate central process reads the slots and performs direct OpenVINO inference.
   - DL Streamer inference elements are bypassed in the committed configuration.

2. **End-to-end DL Streamer architecture**
   - One GStreamer/DL Streamer graph owns RTSP ingestion, decode, inference, tracking, face analysis, smoke/fire, and the secondary branch.
   - Primary frames remain in VA/GPU memory through primary inference.
   - DL Streamer elements such as `gvadetect`, `gvatrack`, `gvaclassify`, and `gvapython` perform or connect the analytics stages.

Running `edge_app/run.sh` on either branch starts the same SentryCV shared-memory architecture. The end-to-end implementation runs only when `dlstreamer_pipeline/run_cascade.sh` is launched separately.

## 2. Git and branch relationship

| Item | Value |
|---|---|
| `SentryCV_Pipeline` tip during comparison | `79a387a` |
| First DL Streamer commit | `7403693` — Add DL Streamer pipeline |
| Second DL Streamer commit | `a4cdaa7` — Fix gait memory leak |
| Existing application changes | None |
| New files | 17 files under `dlstreamer_pipeline/` |
| Net source change | 1,044 added lines |

The following existing areas are identical between the two branches:

- `edge_app/`
- `dashboard/`
- `docs/` that existed at the branch point
- `models/`
- top-level `tools/`
- top-level `README.md`

The branch name can therefore be misleading: the committed default runtime remains the direct-OpenVINO SentryCV application, while the native DL Streamer pipeline is an additional benchmark/integration candidate.

## 3. Terminology

### GStreamer

GStreamer provides the media graph, RTSP source elements, queues, caps negotiation, decode, buffer transport, tees, sinks, and process-level pipeline state.

### VA-API / VA memory

VA-API performs hardware-accelerated video decode and video post-processing on the Intel GPU. `video/x-raw(memory:VAMemory)` means the frame remains in a VA-managed hardware surface instead of ordinary application memory.

### DL Streamer

DL Streamer adds inference and analytics elements to GStreamer, including:

- `gvadetect`
- `gvainference`
- `gvaclassify`
- `gvatrack`
- `gvastreammux`
- `gvastreamdemux`
- `gvapython`
- `gvametaconvert`
- `gvametapublish`

An end-to-end graph can be described as a DL Streamer pipeline even though RTSP ingestion and decode are executed by GStreamer and VA-API elements. More precisely, the **DL Streamer inference role begins at the first `gva*` analytics element**, normally `gvadetect`.

### Direct OpenVINO

The direct path calls the OpenVINO Python API and `AsyncInferQueue` without passing frames through `gvadetect`. The application is responsible for scheduling, output decoding, result association, metrics, and secondary admission.

## 4. Implementation A: SentryCV shared-memory architecture

### 4.1 Process-level visual graph

```mermaid
flowchart TB
    SUP["SentryCV supervisor"]

    subgraph INGEST["Four ingest worker processes — five cameras each"]
        direction TB
        W1["Worker 01<br/>cameras 01–05"]
        W2["Worker 02<br/>cameras 06–10"]
        W3["Worker 03<br/>cameras 11–15"]
        W4["Worker 04<br/>cameras 16–20"]
    end

    subgraph CAMERA["Per-camera GStreamer ingest branch"]
        direction LR
        RTSP["RTSP<br/>urisourcebin"] --> DEC["decodebin3<br/>VA-API decode"]
        DEC --> VAP["vapostproc<br/>NV12 VAMemory"]
        VAP --> TEE{"tee"}

        TEE --> PSEL["Primary selection<br/>10 FPS"]
        PSEL --> PSCALE["640×640 NV12<br/>system memory"]
        PSCALE --> PAPP["primary appsink"]

        TEE --> SSEL["Smoke/fire selection<br/>2 FPS"]
        SSEL --> SSCALE["320×320 NV12<br/>system memory"]
        SSCALE --> SAPP["smoke appsink"]
    end

    subgraph SHM["Latest-frame shared memory — bounded, no backlog"]
        PAPP --> PSLOT["Primary /dev/shm slot<br/>one per camera"]
        SAPP --> SSLOT["Smoke /dev/shm slot<br/>one per camera"]
    end

    subgraph CENTRAL["Central direct-OpenVINO process"]
        direction TB
        PRR["Fair round-robin<br/>primary slot readers"]
        SRR["Smoke slot readers"]
        POV["Primary GPU model<br/>batch 1, four async requests"]
        SOV["Smoke/fire GPU model<br/>batch 1, one async request"]
        POST["CPU output decoding<br/>boxes, labels, confidence, NMS"]
        ADMIT["Detection/cadence-based<br/>secondary admission, 0.7 FPS/camera"]
        SEC["Shared NPU secondary models<br/>plate/OCR, face, ReID, gait, scene"]
        MET["Metrics and dashboard state"]

        PRR --> POV --> POST --> ADMIT --> SEC --> MET
        SRR --> SOV --> POST
    end

    SUP --> W1
    SUP --> W2
    SUP --> W3
    SUP --> W4
    W1 & W2 & W3 & W4 --> CAMERA
    PSLOT --> PRR
    SSLOT --> SRR
```

### 4.2 Per-frame sequence

```mermaid
sequenceDiagram
    participant Camera as RTSP camera
    participant Gst as Ingest worker / GStreamer
    participant Slot as /dev/shm latest-frame slot
    participant OV as Central OpenVINO scheduler
    participant Secondary as Secondary NPU pipeline

    Camera->>Gst: Compressed H.264/H.265 packets
    Gst->>Gst: VA-API decode to NV12 VAMemory
    Gst->>Gst: Rate-limit and resize
    Gst->>Slot: Copy system-memory NV12 frame
    Note over Slot: New frame overwrites stale frame
    OV->>Slot: Poll and copy latest consistent snapshot
    OV->>OV: Async GPU inference
    OV->>OV: Decode output in Python
    opt Cadence permits secondary work
        OV->>Secondary: DetectionResult + selected NV12 frame
        Secondary->>Secondary: Tracking, crops and NPU inference
    end
```

### 4.3 Where DL Streamer participates

The committed configuration contains:

```json
"primary_backend": "openvino"
```

and the smoke/fire backend is also `openvino`.

As a result:

- `gvastreammux`, `gvadetect`, and `gvastreamdemux` are not placed in the active primary or smoke graph.
- GStreamer and VA-API still perform RTSP ingestion, decode, rate limiting, scaling, and appsink delivery.
- The central process performs inference through direct OpenVINO APIs.
- The installed DL Streamer environment still supplies related runtime packages and bindings, but DL Streamer inference does not consume the shared-memory frames.

The source-to-inference handoff is:

```text
urisourcebin
  → decodebin3
  → vapostproc / VAMemory NV12
  → videorate
  → system-memory NV12
  → appsink callback
  → seqlock-protected /dev/shm slot
  → SharedFrameReader
  → OpenVINO AsyncInferQueue
```

### 4.4 Shared-memory behavior

Each camera and stream type has a single-writer/single-reader latest-frame slot.

- A sequence counter implements a seqlock.
- An odd sequence means the producer is writing.
- An even, unchanged sequence means the reader obtained a consistent frame.
- A newer frame overwrites an older unconsumed frame.
- The design bounds memory and prevents a growing latency backlog.
- It does not guarantee that every selected frame will be inferred.

### 4.5 Operational characteristics

- Four ingest workers serve five logical cameras each.
- A worker failure affects its five-camera group rather than all ingest.
- The supervisor restarts failed workers after a backoff.
- The central inference process is separately supervised and restarted.
- A central inference failure temporarily affects inference for all cameras, although ingest workers can continue.
- Configuration is managed through `edge_app/config.json`.
- Metrics and health are integrated with the dashboard.

## 5. Implementation B: end-to-end DL Streamer architecture

### 5.1 Complete visual graph

The current script creates one large `gst-launch-1.0` pipeline containing a repeated source block for every camera. Model resources are shared across those blocks using common `model-instance-id` values.

```mermaid
flowchart TB
    subgraph ONE["One GStreamer / DL Streamer process for all cameras"]
        direction TB

        subgraph SRC["Repeated once per camera"]
            direction LR
            RTSP["RTSP<br/>urisourcebin"] --> DEC["decodebin3<br/>VA-API decode"]
            DEC --> VAP["vapostproc<br/>NV12 VAMemory"]
            VAP --> RATE["videorate<br/>10 FPS"]
            RATE --> T0{"tee"}
        end

        subgraph PRIMARY["Primary zero-copy analytics path"]
            direction LR
            T0 --> QP["leaky queue"]
            QP --> DET["gvadetect on GPU<br/>VA-surface sharing<br/>shared model-instance-id"]
            DET --> TRACK["gvatrack"]
            TRACK --> TS{"secondary tee"}
            TS --> FACEDET["gvadetect SCRFD on GPU<br/>person ROIs every 43 frames"]
            FACEDET --> FACEID["gvaclassify on NPU<br/>alignment + AdaFace"]
            FACEID --> FPS["gvafpscounter"]
            FPS --> OUT1["fakesink"]
        end

        subgraph FIRE["Smoke/fire side branch"]
            direction LR
            T0 --> FQ["leaky queue<br/>2 FPS"]
            FQ --> FSCALE["GPU scale 320×320"]
            FSCALE --> FDL["Download/convert to<br/>system-memory BGR"]
            FDL --> FDET["gvadetect smoke/fire<br/>GPU + OpenCV preprocessing"]
            FDET --> OUT2["fakesink"]
        end

        subgraph SECONDARY["Python/NPU secondary side branch"]
            direction LR
            TS --> SQ["leaky queue<br/>1 FPS input"]
            SQ --> STASH["gvapython Stash<br/>capture DL Streamer metadata"]
            STASH --> SSCALE["GPU scale to 640×360 BGRx"]
            SSCALE --> SPY["gvapython Secondary<br/>0.7 FPS/camera"]
            SPY --> NPU["Shared NPU models<br/>plate/OCR, ReID, gait, scene"]
            NPU --> OUT3["fakesink"]
        end
    end
```

### 5.2 Where DL Streamer starts

The single graph owns the entire media flow, beginning with `urisourcebin`, but the first DL Streamer inference-specific element is:

```text
gvadetect model=... device=GPU pre-process-backend=va-surface-sharing
```

The complete primary path is:

```text
RTSP
  → GStreamer source and decode
  → VA-API NV12 surface
  → DL Streamer gvadetect
  → DL Streamer gvatrack
  → DL Streamer ROI gvadetect
  → DL Streamer gvaclassify
  → sink
```

There is no `/dev/shm` transfer on the primary path.

### 5.3 Model sharing

The script repeats a `gvadetect` element inside every camera branch but assigns the same `model-instance-id` when `DET_SHARED=1`. This shares the detector model/request resources across streams.

This is resource sharing, but it is not automatically the same as true batch-N execution. The documented command does not set `DET_BATCH`; consequently, frames can share one inference request pool without being combined into a single neural-network batch.

### 5.4 Detection metadata and cascades

DL Streamer attaches detection metadata to the corresponding GStreamer buffer.

- `gvatrack` consumes primary boxes directly.
- The face detector runs only on regions labelled `person`.
- Face classification consumes face regions directly.
- The Python secondary branch captures normalized boxes before resizing because the resize path drops that metadata.
- Camera identity and timestamps are used to associate the captured boxes with the resized frame.

This avoids reconstructing primary box/frame associations in a separate inference process.

### 5.5 Secondary reuse and gait cleanup

The end-to-end pipeline reuses `edge_app.secondary.SecondaryPipeline` through `gvapython`.

- One shared model set is created per pipeline process.
- A Python lock serializes secondary processing across cameras, matching the single-worker behavior of the SentryCV secondary pipeline.
- The side branch receives 1 FPS per camera and processes seven out of every ten frames, producing approximately 0.7 FPS per camera.
- Face processing is disabled in this reused secondary path because the main DL Streamer chain already performs face detection and embedding.

Commit `a4cdaa7` added removal of expired gait track buffers. The commit records previous growth of approximately 6 MB/minute at 20 cameras and reports flat memory around 1.95 GB during an eight-hour soak after the fix.

### 5.6 Current integration limitations

- Analytics results terminate at `fakesink`.
- `gvametaconvert`, `gvametapublish`, or an appsink/API integration is still needed for production result delivery.
- Per-camera reconnect is not implemented in the script.
- Automatic process restart is not implemented in the script.
- All cameras share one process-level failure domain.
- Several model, virtual-environment, and working-directory paths are hard-coded for the benchmark machine.
- Some model binaries used by the script are not committed.

## 6. DL Streamer group-ingestion support

DL Streamer supports grouped and multi-stream ingestion. There are three relevant forms.

### 6.1 Multiple source chains in one pipeline

```mermaid
flowchart LR
    C1["Camera 1"] --> D1["Decode 1"] --> I1["Inference element 1"]
    C2["Camera 2"] --> D2["Decode 2"] --> I2["Inference element 2"]
    C3["Camera 3"] --> D3["Decode 3"] --> I3["Inference element 3"]
    I1 & I2 & I3 --> P["One GstPipeline / process"]
```

This is the form used by `run_cascade.sh`: one process and one GStreamer pipeline, with repeated source branches and shared inference model IDs.

### 6.2 Explicit stream mux/demux

`gvastreammux` can assemble frames from multiple source pads, carry stream/batch metadata, send them through shared inference, and `gvastreamdemux` can route them back to their originating streams.

```mermaid
flowchart TB
    C1["RTSP 1"] --> D1["Decode + normalize"] --> M1["mux.sink_0"]
    C2["RTSP 2"] --> D2["Decode + normalize"] --> M2["mux.sink_1"]
    C3["RTSP 3"] --> D3["Decode + normalize"] --> M3["mux.sink_2"]

    M1 & M2 & M3 --> MUX["gvastreammux<br/>PTS-aligned multi-stream container"]
    MUX --> DET["one shared gvadetect"]
    DET --> DEMUX["gvastreamdemux"]

    DEMUX --> O1["Camera 1 tracking/output"]
    DEMUX --> O2["Camera 2 tracking/output"]
    DEMUX --> O3["Camera 3 tracking/output"]
```

The `edge_app/pipeline.py` fallback path already constructs this graph when `primary_backend=dlstreamer`:

```text
per-camera decode
  → normalize identical caps
  → gvastreammux
  → shared gvadetect
  → gvastreamdemux
  → per-camera appsink result
```

The committed `primary_backend=openvino` configuration bypasses it.

### 6.3 Independently supervised DL Streamer groups

Grouping is also a process-deployment choice. An application can launch multiple DL Streamer graphs and assign a subset of cameras to each graph.

```mermaid
flowchart TB
    SUP["Supervisor"]

    SUP --> G1["DL Streamer worker 1<br/>cameras 01–05"]
    SUP --> G2["DL Streamer worker 2<br/>cameras 06–10"]
    SUP --> G3["DL Streamer worker 3<br/>cameras 11–15"]
    SUP --> G4["DL Streamer worker 4<br/>cameras 16–20"]

    G1 & G2 & G3 & G4 --> META["Metadata/event aggregation"]
    META --> DASH["Dashboard / publisher / storage policy"]
```

DL Streamer does not automatically choose the group size or supervise the processes. The application or DL Streamer Pipeline Server provides that lifecycle layer.

### 6.4 Grouping does not eliminate per-stream decode

Every compressed RTSP stream remains stateful and requires its own source, depay/parser, and H.264/H.265 decoder context:

```text
RTSP camera N
  → RTSP session N
  → depay/parser N
  → decoder N
  → decoded frame N
```

Grouping normally occurs after decode and after the streams have compatible format, resolution, memory type, and frame-rate caps.

### 6.5 Muxing is not automatically true neural-network batching

True cross-stream batch inference also requires:

- a model that accepts the selected batch dimension;
- compatible frame sizes, formats, and memory types;
- suitable `batch-size` and inference configuration;
- enough available frames within the mux wait window;
- supported behavior in the installed DL Streamer/OpenVINO versions.

Mux synchronization also introduces a policy decision. A slow or disconnected camera must not indefinitely block faster streams. `sync-mode`, maximum wait time, queue limits, PTS tolerance, leaky queues, and reconnect behavior must be configured and tested.

## 7. Side-by-side technical comparison

| Area | SentryCV shared-memory/direct OpenVINO | End-to-end DL Streamer |
|---|---|---|
| RTSP owner | Four grouped ingest workers | One graph in the current script |
| Cameras per process | Five ingest cameras; central inference sees all | All 20 in current benchmark |
| Decode | Per-camera VA-API | Per-camera VA-API |
| Primary memory path | VAMemory → system NV12 → `/dev/shm` → inference copy | VAMemory retained into `gvadetect` |
| Primary inference API | OpenVINO `AsyncInferQueue` | DL Streamer `gvadetect` backed by OpenVINO |
| Scheduling | Explicit fair round-robin | GStreamer queues, timestamps, inference request pool |
| Primary postprocessing | Python/NumPy | DL Streamer C++ model-proc |
| Metadata | Python detection structures | Attached to GStreamer buffers |
| Tracking | Python secondary tracking | `gvatrack` in graph |
| Face cascade | Central secondary NPU path | GPU ROI detector + NPU classifier in graph |
| Smoke/fire | Separate shared-memory slot and direct OpenVINO | Side branch and `gvadetect` |
| Secondary | Central bounded worker | `gvapython` side branch reusing SentryCV code |
| Frame backlog | Latest frame overwrites stale frame | Leaky bounded queues and rate limits |
| Failure isolation | Five-camera ingest groups; central inference common | All cameras share current pipeline process |
| Restart | Supervisor-managed | Not implemented by benchmark script |
| Camera reconnect | Worker/group retry behavior | Listed as an open integration item |
| Dynamic configuration | JSON and generation replacement | Shell environment and graph reconstruction |
| Result publication | Integrated metrics/dashboard | Currently `fakesink` and logs |
| Multiple consumers | Shared-memory boundary can be extended | Requires branch/output integration |
| Debug model | Separate components and metrics | Pipeline element tracing and graph diagnosis |

## 8. Pros and cons

### 8.1 End-to-end DL Streamer

#### Pros

- Higher measured throughput in the recorded tests.
- Lower measured process memory.
- Zero-copy primary path from VA decode into GPU inference.
- Less full-frame memory bandwidth and fewer application-level copies.
- Lower potential decode-to-inference latency.
- Detection metadata stays attached to the correct frame.
- Natural ROI cascades for tracking, face detection, and classification.
- Leaky queues and rate limiting discard stale work close to the source.
- GStreamer/DL Streamer provides much of the media and inference plumbing.
- `gvametaconvert` and `gvametapublish` can provide standard result-publication paths once integrated.
- `gvastreammux`/`gvastreamdemux` support explicit multi-stream grouping.

#### Cons

- The current 20-camera script creates a large common failure domain.
- Per-camera reconnect and process supervision are not integrated.
- Adding or removing a camera requires dynamic graph code or graph reconstruction.
- Large graph strings become difficult to inspect and maintain.
- Pipeline stalls, caps failures, and VA surface-pool exhaustion can be difficult to diagnose.
- Runtime behavior is coupled to compatible GStreamer, DL Streamer, VA-API, OpenVINO, GPU, and NPU versions.
- Python side branches download frames and can remove some zero-copy benefits.
- The current script does not publish production results.
- Several paths and model locations are benchmark-machine-specific.
- Sharing a detector reduces duplication but also creates a shared bottleneck/failure point.
- Fixed mux synchronization policies require careful handling of slow or disconnected sources.

### 8.2 Shared-memory/direct OpenVINO

#### Pros

- Clear boundary between camera lifecycle and inference lifecycle.
- Five-camera ingest failure isolation in the current process layout.
- Ingest and inference can be restarted independently.
- Latest-frame slots provide bounded memory and prevent latency buildup.
- Explicit round-robin scheduling provides visible camera fairness.
- Scheduling policies, camera priorities, rate limits, and load shedding are application-controlled.
- Direct Python results are convenient for events, dashboards, and secondary admission.
- OpenVINO request counts, preprocessing, callbacks, and device properties are directly controlled.
- Ingest, transport, inference, and postprocessing can be tested independently.
- A stable system-memory ABI is easier to share across processes than VA surface handles.
- The boundary can be extended to support additional consumers.
- Existing supervisor, metrics, configuration reload, and dashboard behavior are production-oriented.

#### Cons

- It is not zero-copy.
- Frames are copied into shared memory and copied again into a reader snapshot.
- Full-frame movement consumes additional memory bandwidth.
- The measured throughput was slightly lower.
- Process duplication and frame slots increase memory use.
- Appsink callbacks, Python mapping, shared-memory transport, and polling add latency and CPU work.
- Seqlock layout, dimensions, formats, versioning, stale files, and producer health are custom responsibilities.
- The consumer intentionally misses overwritten frames.
- Frame/detection/timestamp correlation is application code rather than native buffer metadata.
- ROI cascades, tracking, cropping, and postprocessing require custom code.
- The central inference process remains a common failure domain for analytics.
- The current implementation is an internal handoff, not yet a general platform-wide ingestion service.

## 9. Recorded performance comparison

These values come from the repository reports and commit messages. They were not produced by a new controlled A/B benchmark during this comparison, so they should be treated as indicative rather than perfectly apples-to-apples.

| Metric | SentryCV shared-memory pipeline | End-to-end DL Streamer |
|---|---:|---:|
| Logical cameras | 20 | 20 |
| Primary target | 200 FPS | 200 FPS |
| Recorded primary inference | 191.5 FPS | 200 FPS |
| Smoke/fire inference | 40.0 FPS | 40 FPS |
| Combined inference | 231.5 FPS | 240 FPS |
| Secondary processing | 13.2 FPS | approximately 13.4 FPS |
| Primary average latency | 17.530 ms | not recorded in the summary |
| Primary p95 latency | 28.835 ms | not recorded in the summary |
| Application/cgroup memory | approximately 3.2–3.7 GiB | approximately 1.9–1.95 GB |
| System CPU | approximately 29–40% | approximately 37% |
| GPU compute | commonly 88–99% | approximately 98% |
| GPU decode | commonly 21–23% | not recorded in the summary |

The recorded combined-throughput difference is approximately 3.7% in favor of the end-to-end DL Streamer implementation. Its more significant measured advantage is lower memory use and removal of the primary full-frame shared-memory handoff.

## 10. Selection guidance

| Priority | Better starting point |
|---|---|
| Maximum primary FPS | End-to-end DL Streamer |
| Lowest memory use | End-to-end DL Streamer |
| Zero-copy GPU path | End-to-end DL Streamer |
| Native ROI cascades | End-to-end DL Streamer |
| Fixed camera topology | End-to-end DL Streamer |
| Camera-group failure isolation | Shared-memory design, or grouped DL Streamer workers |
| Dynamic camera management | Shared-memory design today |
| Multiple independent frame consumers | Shared-memory/common-ingest design |
| Custom fairness and priority policy | Direct OpenVINO scheduler |
| Python/business-logic integration | Direct OpenVINO scheduler |
| Independent component testing | Shared-memory/direct OpenVINO |
| Stable cross-process frame boundary | System-memory NV12 |
| Minimal full-frame copying | End-to-end DL Streamer |

## 11. Recommended production-oriented design

A practical design combines DL Streamer data locality with SentryCV-style process supervision.

```mermaid
flowchart TB
    SUP["SentryCV supervisor"]

    subgraph G1["DL Streamer worker 01 — cameras 01–05"]
        A1["5× RTSP + VA decode"] --> M1["normalize + gvastreammux"]
        M1 --> D1["shared primary gvadetect"]
        D1 --> X1["gvastreamdemux"]
        X1 --> C1["per-camera tracking/cascades"]
    end

    subgraph G2["DL Streamer worker 02 — cameras 06–10"]
        A2["5× RTSP + VA decode"] --> M2["normalize + gvastreammux"]
        M2 --> D2["shared primary gvadetect"]
        D2 --> X2["gvastreamdemux"]
        X2 --> C2["per-camera tracking/cascades"]
    end

    subgraph G3["DL Streamer worker 03 — cameras 11–15"]
        A3["5× RTSP + VA decode"] --> M3["normalize + gvastreammux"]
        M3 --> D3["shared primary gvadetect"]
        D3 --> X3["gvastreamdemux"]
        X3 --> C3["per-camera tracking/cascades"]
    end

    subgraph G4["DL Streamer worker 04 — cameras 16–20"]
        A4["5× RTSP + VA decode"] --> M4["normalize + gvastreammux"]
        M4 --> D4["shared primary gvadetect"]
        D4 --> X4["gvastreamdemux"]
        X4 --> C4["per-camera tracking/cascades"]
    end

    SUP --> G1
    SUP --> G2
    SUP --> G3
    SUP --> G4

    C1 & C2 & C3 & C4 --> PUB["Metadata/event publisher<br/>no full-frame transfer"]
    PUB --> AGG["Central aggregation, health and dashboard"]
```

Expected benefits:

- VA-memory zero-copy between decode and primary inference.
- DL Streamer metadata, tracking, and ROI cascades.
- Five-camera failure isolation.
- Independent group restart and health monitoring.
- Smaller graphs than a single 20-camera graph.
- Metadata transfer instead of full-frame shared-memory transfer.
- Retention of the existing supervisor/dashboard model.

Expected trade-offs:

- Four compiled primary detector instances instead of one global instance.
- Higher accelerator memory than the single-process DL Streamer benchmark.
- Potentially lower peak throughput than one global shared request pool.
- Results and metrics still require a defined inter-process schema.
- Group sizes and mux timing must be benchmarked.

Recommended group-size experiments:

1. Four workers × five cameras.
2. Two workers × ten cameras.
3. Five workers × four cameras.
4. One 20-camera worker as the throughput ceiling/control case.

Compare each using the same footage, model files, inference cadence, warm-up period, duration, accuracy checks, GPU/NPU settings, and result-publication behavior.

## 12. Code map

### SentryCV shared-memory implementation

| File | Responsibility |
|---|---|
| [`edge_app/config.json`](../edge_app/config.json) | Active backends, cameras, rates, models, worker grouping |
| [`edge_app/pipeline.py`](../edge_app/pipeline.py) | RTSP ingestion, VA decode, rate limiting, appsinks, optional DL Streamer mux path |
| [`edge_app/main.py`](../edge_app/main.py) | Worker setup and shared-frame writers |
| [`edge_app/shared_frames.py`](../edge_app/shared_frames.py) | Seqlock-protected `/dev/shm` latest-frame slots |
| [`edge_app/direct_inference.py`](../edge_app/direct_inference.py) | Central OpenVINO scheduling, postprocessing and secondary admission |
| [`edge_app/secondary.py`](../edge_app/secondary.py) | Tracking, crops and NPU secondary analytics |
| [`edge_app/supervisor.py`](../edge_app/supervisor.py) | Process grouping, restart, reload and aggregate metrics |
| [`docs/end-to-end-session-report.md`](end-to-end-session-report.md) | Detailed SentryCV measurements and design history |

### End-to-end DL Streamer implementation

| File | Responsibility |
|---|---|
| [`dlstreamer_pipeline/README.md`](../dlstreamer_pipeline/README.md) | Design, recorded results, run command and open items |
| [`dlstreamer_pipeline/run_cascade.sh`](../dlstreamer_pipeline/run_cascade.sh) | Builds and launches the complete graph |
| [`dlstreamer_pipeline/pipeline_2cameras.txt`](../dlstreamer_pipeline/pipeline_2cameras.txt) | Expanded two-camera example graph |
| [`dlstreamer_pipeline/secondary_branch.py`](../dlstreamer_pipeline/secondary_branch.py) | `gvapython` entry module |
| [`dlstreamer_pipeline/sec_shared.py`](../dlstreamer_pipeline/sec_shared.py) | Shared secondary models, metadata handoff, counters and gait cleanup |
| [`dlstreamer_pipeline/sec_summary.py`](../dlstreamer_pipeline/sec_summary.py) | Summarizes secondary benchmark output |
| [`dlstreamer_pipeline/tools/`](../dlstreamer_pipeline/tools/) | Model preparation, comparison, quantization and GPU measurement utilities |

## 13. External DL Streamer references

- [DL Streamer project and feature overview](https://github.com/open-edge-platform/dlstreamer)
- [DL Streamer user guide](https://github.com/open-edge-platform/dlstreamer/blob/main/docs/user-guide/index.md)
- [DL Streamer element reference, including `gvastreammux` and `gvastreamdemux`](https://github.com/open-edge-platform/dlstreamer/blob/main/docs/user-guide/elements/elements.md)

## 14. Final conclusion

The choice is not “DL Streamer versus grouped ingestion.” DL Streamer supports grouped ingestion, shared model instances, explicit stream mux/demux, and multiple independently deployed pipeline groups.

The actual architectural decision is:

```text
Keep decoded frames local to a DL Streamer graph
and transfer only analytics metadata
```

versus:

```text
Create a stable system-memory boundary after decode
and let an independent process schedule inference
```

The first optimizes frame locality, memory traffic, and native cascades. The second optimizes decoupling, scheduling control, process boundaries, and reuse. For SentryCV, multiple supervised DL Streamer groups are the strongest candidate for combining the advantages of both designs, subject to a controlled benchmark and completion of reconnect, supervision, configuration, and result-publication work.
