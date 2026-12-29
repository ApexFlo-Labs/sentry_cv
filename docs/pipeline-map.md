# Application pipeline and refinement baseline

Source review: 2026-12-26, checkout `17337b4`, including the existing local grouped-pipeline work.
This is a source-level map, not confirmation of the image currently deployed on another host.

## Which application is which

| Area | Role | Entry point |
| --- | --- | --- |
| `edge_app/` | Original bare-metal runtime; grouped ingest workers and a central direct OpenVINO scheduler. Some secondary/model code is reused downstream. | `edge_app/run.sh` → `supervisor.py` |
| `dashboard/` | Original local test dashboard: RTSP publisher selection and edge-service telemetry. Paths and service names target the original machine. | `dashboard/server.py` |
| `dlstreamer_pipeline/` | DL Streamer inference baseline and opt-in grouped batching experiment. | `run_cascade.sh`, `run_grouped.sh` |
| `dlstreamer_pipeline/integrate/` | DL Streamer engine integrated with event rules, shared identity models and delivery. | `integrate9.py` |
| `dlstreamer_pipeline/integrate/contract_image/` | Container assembly, lifecycle/recovery changes, V9 schemas, scene windows and face enrollment. Primary refinement target assumed for this review. | `Dockerfile` → `dls_entrypoint.py` |

The root README and original runtime reports describe the earlier edge application. In particular, its discard-only sink and its model cadences must not be assumed to describe the integrated container.

## Build and startup

`contract_image/build.sh` copies the integration code, reused edge code and models into a separate build context. It then applies **16 ordered Python patch scripts**. These change Python and C sources, including the inference graph, event rules, pixel access, recovery and wire formats. C helpers are compiled against the pinned base image libraries. The checkout's unpatched `integrate9.py` alone is therefore insufficient to describe production behavior.

The runtime supervisor uses `runtime/traffic_pilot_runtime/`. The image installs `runtime/image_schema_v9/` and links `image_schema` to it. Names such as `V8EventPipeline` and `V8HandoffScheduler` remain in the implementation even though the assembled image declares V9 and patches the output boundary accordingly.

Startup sequence:

1. `dls_entrypoint.py` extends the solution supervisor with per-camera apply confirmation, rollback, worker restarts and enrollment management.
2. The supervisor validates desired state, resolves cameras and writes generated worker configuration.
3. `worker_root/services/worker/stream_fleet_openvino.py` supplies a controlled DL Streamer environment and executes the integrated engine.
4. The engine creates camera branches, shared model services, per-camera event processes and delivery services.
5. Runtime endpoints expose `/healthz`, `/readyz` and `/metrics` on port 8080 by default.

## Camera-to-event data flow

```mermaid
flowchart TD
    D[Desired state and camera secrets] --> S[Supervisor and revision validation]
    S --> E[Integrated DL Streamer engine]
    C[Camera stream] --> V[Independent source and VA decode]
    E --> V
    V --> M[Requested FPS selection and motion gate]
    M --> P[Shared GPU vehicle/person detector and tracker]
    P --> A[Native-frame plate/OCR and face processing]
    V --> F[Fire/smoke branch]
    A --> R[C metadata and pixel rings in shared memory]
    F --> R
    R --> W[Per-camera event process]
    W <--> I[Shared body, gait, scene and action model services]
    W --> H[Shared delivery scheduler]
    H --> L[Local delivery agent]
    V --> SW[Optional scene-window capture]
    SW --> W
    S --> EN[Optional enrollment process and live session]
    EN --> H
```

### Inference and pixels

- Each camera has its own source lifecycle. Primary detection shares an OpenVINO GPU model instance across camera branches and uses VA surface sharing.
- Tracking feeds person/vehicle lifecycle, zones, line crossing, counting and identity association. The image selects `zero-term` tracking and adds body/face reconnection behavior through patches.
- Optional branches are gated by the camera's configured use cases. Turning off output bindings can therefore avoid optional inference work, rather than merely filtering events afterward.
- The image enables native-frame plate processing, including size/change/confirmation gates. Defaults select plate work every fifth frame and qualifying vehicles at least 80 pixels wide. Face detection defaults to every fifth frame. The assembled C path and environment determine the actual device/preprocessing behavior.
- The Dockerfile selects NPU fire inference, while earlier baseline reports describe GPU fire inference. Compare performance only with the effective image settings recorded.
- C probes publish metadata into bounded shared-memory rings. Per-camera event processes consume it; overwritten or unavailable items must be accounted for.
- Original pixels are retained for on-demand access. Lazy frames, GPU JPEG encoding, region decode and shared-memory package transfer reduce full-frame copies. Geometry, crops and evidence must remain associated with the correct source timestamp.

### Event rules and shared models

`event_worker_shm.py` adapts detector/tracker metadata into packets consumed by `v8code/pipeline/v8_events.py`. Rules manage presences, zone episodes, line crossings, counts, plate outcomes, hazards, face observations and embeddings.

`model_server.py` shares compiled identity models instead of loading a full model set per camera. The assembled version also supports scene/action work. Remote extractors preserve the rule-side preprocessing and submit inference requests to this service.

The final patch gives each event-process incarnation private request/reply channels and process-specific request IDs. This addresses two documented failure modes: a restarted camera inheriting a locked reply queue, and a torn request blocking all cameras on a shared request queue. Keep this wiring intact when changing multiprocessing or model scheduling.

### Scene windows

`scene_windows.py` implements a separate `scene_windows` binding; it does not implicitly enable `scene_search`. Desired state controls the public inputs. Internal selection policy is documented in `contract_image/SCENE_WINDOWS_CV.md`.

Current internal defaults include four-second windows, four semantic samples and action analysis when requested. Motion and scope changes select active windows; settled and quiet observations provide additional coverage. Clips are off by default. When enabled, full-view MP4 evidence is selected for particular activity/scene/action transitions; other sent windows use JPEG evidence. Pressure and media failures have explicit fallback states.

### Delivery and enrollment

`handoff_host.py` and the patched `sentinel_v8_handoff.py` assemble and schedule observations, embeddings and evidence for the local agent. The scheduler handles bounded admission, replaceable observations, priority, retries and acknowledgement validation. Scene windows consume the replaceable budget. Status-file failures are best effort after the V9 delivery patch.

Face enrollment is opt-in (`FACE_ENROLLMENT=0` by default). `enrollment_manager.py` coordinates camera ownership with the normal engine: release the camera, confirm application, launch enrollment, then return the camera through the same revision lock. The `enrollment/` package implements capture, face quality/pose checks, operator interaction, approved candidates and final package submission through the shared delivery path. Durable manifests require six to nine approved crops.

## Configuration and recovery boundaries

- Invalid desired state keeps the last valid configuration and reports readiness failure.
- Same-deployment changes apply camera by camera. Confirmation uses the generated configuration's digest; failed or timed-out application attempts restore the previous configuration.
- Source/FPS changes rebuild the affected source; other settings can reconfigure rules/models or restart the affected event process, depending on the change.
- Deployment replacement stops the worker before starting its replacement. Failed startup attempts restore the last valid revision.
- Camera source failures retry independently. Event-process failures have local recovery; engine failures have supervisor restart/backoff.
- Shared detector, model-service and delivery resources remain common dependencies. Per-camera process isolation alone does not prove end-to-end progress.

## Refinement priorities

1. **Establish an effective-runtime baseline.** Record source commit, assembled patch set, image digest, driver versions, devices, camera bindings, resolution, requested FPS and model identities. Separate engine inference FPS, event-worker consumption and agent-accepted packages.
2. **Verify progress and recovery.** Exercise camera disconnect/reconnect, event-process termination mid-request, model-service failure, slow/unavailable agent, storage exhaustion and revision rollback. Judge success by resumed event/delivery progress as well as health endpoints.
3. **Protect analytics and evidence correctness.** Validate frame/track association, crop coordinates, plate confirmation, identity reconnection, slow line crossings and scene-window media coverage with annotated examples.
4. **Tune capacity with controlled comparisons.** Measure per-camera fairness, latency, ring overwrites, model waits and queue pressure. Treat `run_grouped.sh` as an experiment separate from the integrated container; it is not wired into its build path.
5. **Make changes easier to verify.** Add a repeatable developer check for temporary assembly plus hardware-free regressions. Consider consolidating patches only after behavior is covered; text replacement order is currently part of the build contract.
6. **Choose the operator UI target.** The existing dashboard reads original edge-service metrics and does not currently represent all integrated V9 lifecycle, delivery, scene and enrollment states.

## Checks performed during this review

| Check | Result |
| --- | --- |
| Existing V9 reference validator | Passed: 11 schemas, 16 legacy-shape V9 observations, enrollment examples and rejection checks |
| Image environment allow-list | Passed: zero image-set switches dropped |
| All 16 production patches, applied in build order to a temporary copy | Passed |
| Syntax parsing of assembled integration Python | Passed: 82 files |
| Full pytest regressions | Not run: system Python lacks pytest, NumPy and OpenCV |
| Container build, model inference and live-camera capacity | Not run; OpenVINO is also absent from system Python |

The V9 release manifest still has no qualified CV image/digest and lists container, agent and hardware qualification as pending. Static validation does not establish deployment qualification or current live performance.
