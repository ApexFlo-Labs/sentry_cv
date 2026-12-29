# DL Streamer integrate pipeline with Sentry V9 schemas and enrollment.
# Base: the published V8 runtime v8-r2, used ONLY for its OS / DL Streamer 2026.2 / OpenVINO 2026.2 / GPU+NPU user
# space and uid 10001; our V8 application and models are removed below and never run in this image.
ARG BASE
FROM ${BASE}
ARG SRC_COMMIT
USER 0:0
# GPU drivers: ONE set is installed (user decision 2026-12-02 at the merge of Chandana's 0dd0a09..2906e63): ours below
# (gpu_debs.sha256, compute 26.40), which the scene-window / zone tests ran on. Her argus-2 set (gpu_drivers/, compute
# 26.31, 0 hangs in ~20 runs there) is kept in the repo but not installed, so the two never mix.
RUN rm -rf /opt/traffic-pilot /models /opt/sentinel-gst-plugins
# newer Intel GPU user space (user decision 2026-11-30, after i915 "Fence expiration" GPU hangs with the base's 25.18
# compute runtime / IGC 2.11 / media 25.2.4 on .64, .92 and argus-2): the exact .debs pinned in gpu_debs.sha256
# (kobuk-team/intel-graphics PPA, signed), copied in by build.sh when GPU_DEBS is set; empty folder = base stack unchanged
COPY gpu-debs /tmp/gpu-debs
RUN if ls /tmp/gpu-debs/*.deb >/dev/null 2>&1; then dpkg -i /tmp/gpu-debs/*.deb && dpkg --audit; fi; rm -rf /tmp/gpu-debs
# Ubuntu's python3-gst-1.0 (GStreamer 1.24 bindings) shadows DL Streamer's 1.28 bindings for the same files; her engine
# was measured with DL Streamer's (Gst.init(None) fails with Ubuntu's). Remove only the files DL Streamer also ships.
RUN cd /usr/lib/python3/dist-packages/gi/overrides && rm -f Gst.py GstAudio.py GstPbutils.py GstVideo.py _gi_gst.cpython-312-x86_64-linux-gnu.so __pycache__/Gst*.pyc
COPY --chown=0:0 --chmod=755 dls /opt/dls-integrate
# fixed-shape SigLIP for the NPU: her engine writes it on first start, but the root filesystem is read-only at run time
RUN python3 -c "import openvino as ov; m = ov.Core().read_model('/opt/dls-integrate/home/chandana_optimization/group_ingest/secmodels/scene/openvino/siglip2-base-patch16-224.xml'); m.reshape([1, 3, 224, 224]); ov.save_model(m, '/opt/dls-integrate/home/chandana_optimization/integrate/models/siglip2-base-patch16-224-static.xml')" \
 && python3 -m compileall -q /opt/dls-integrate/home /opt/dls-integrate/runtime /opt/dls-integrate/worker-root

# V8 contract runtime (supervisor): desired state, readiness, health, metrics, delivery socket
ENV TRAFFIC_PILOT_ROOT=/opt/dls-integrate/worker-root \
    DLS_INTEGRATE_ROOT=/opt/dls-integrate/home/chandana_optimization \
    HOME=/opt/dls-integrate/home \
    PYTHONPATH=/opt/dls-integrate/runtime:/opt/intel/dlstreamer/gstreamer/lib/python3/dist-packages:/opt/intel/dlstreamer/python \
    DESIRED_STATE_PATH=/configs/desired_state.json \
    APEXFABRIC_SECRETS_ROOT=/run/secrets/sentinel/cameras \
    APEXFABRIC_STATE_ROOT=/tmp/sentinel/state \
    APEXFABRIC_GENERATED_DIR=/tmp/sentinel/generated \
    APEXFABRIC_PLAN_DIR=/plans \
    SNAPSHOT_ROOT=/tmp/sentinel/state/snapshots \
    ANALYTICS_EVENT_LOG_PATH=/tmp/sentinel/state/events/analytics.jsonl \
    SENTINEL_CV_HANDOFF_STATUS_PATH=/tmp/sentinel/generated/v8_handoff_status.json \
    SENTINEL_DELIVERY_AGENT_SOCKET=/run/sentinel-delivery/agent.sock \
    SENTINEL_TELEMETRY_INTERVAL_SECONDS=2 \
    WORKER_CAMERA_INITIALIZATION_SECONDS=600 \
    APEX_API_PORT=8080
# Enrollment is opt-in and runs as a separate process using the baked-in face models.
ENV FACE_ENROLLMENT=0 ENROLL_FPS=8 ENROLL_SCRFD_DEVICE=GPU ENROLL_POSE_DEVICE=NPU ENROLL_EMBED_DEVICE=GPU \
    ENROLL_SCRFD_PATH=/opt/dls-integrate/home/chandana_optimization/group_ingest/secmodels/traffic-v11/face/openvino/scrfd_500m.onnx \
    ENROLL_WHENET_PATH=/opt/dls-integrate/home/chandana_optimization/integrate/models/whenet_fp16.xml \
    ENROLL_ADAFACE_PATH=/opt/dls-integrate/home/chandana_optimization/group_ingest/secmodels/traffic-v11/face/openvino/adaface_ir101_int8.xml
# her final configuration (run_best20.sh + run_full9.sh + run_integrate.sh defaults); test/measurement switches are not set
ENV HANDOFF_PROCESS=1 HANDOFF_QUEUE=64 PIX_VIA_MAP=1 CFACES=1 POLICY_OURS=1 \
    PIX_JPEG=1 PIX_JPEG_OD=1 PIX_ON_DEMAND=1 PIX_LAZY=1 PIX_HELD=48 REGION_DECODE=1 PKG_SHM=1 \
    VEH_MODEL=/opt/dls-integrate/home/chandana_optimization/integrate/models/vehicle_qaft_int8_b1.xml \
    CPU_OPT=threads CPU_OPT_THREADS=2 SCENE_ACTION_DEVICE=NPU SCENE_DEVICE=NPU BODY_DEVICE=NPU GAIT_DEVICE=NPU HEAD_POSE_DEVICE=NPU \
    WARMUP_S=120 T_GAIT_SCALE=1 \
    HEAD_POSE_MAX_PITCH_DEGREES=40 HEAD_POSE_MAX_YAW_DEGREES=50
# HEAD_POSE_MAX_*: face pose limits (C gate + Python re-check), was 25/35; high side cameras (camera88) lost most faces;
# 40/50 tested on 9 cameras 2026-12-29, eye-level unchanged (user request 2026-12-29)
# option A (her run_option_a.sh, commit d6d8d81; user decision 2026-11-24): plates + OCR inside the graph on the native
# frame (NPU), vehicles >= 80 px, every 5th frame, confirmed plates skipped 60 s, unchanged vehicles skipped; faces every 5th
ENV PLATE_INLINE=1 PLATE_SELECT=1 PLATE_VEH_MIN_W=80 PLATE_PREPROC=opencv PLATE_NIREQ=4 PLATE_INTERVAL=1 \
    PLATE_C_EVERY=5 PLATE_STATE=1 PLATE_CHANGE=1 FACE_INTERVAL=5 FIRE_DEVICE=NPU \
    PLATE_CONFIRM_CONF=0.88 PLATE_C=1
# tracking (user decision 2026-11-25, B+C): T2's tracker type (box + appearance) and V8's body reconnect fed with a body
# vector when a new person track appears while a lost person could be reconnected (tracking_patch.py; measured on
# MOT17-02: 1.04 presences per real person vs 1.16 before, T2 1.06; 100-170 reconnects vs 6, T2 108)
ENV TRACKER_TYPE=zero-term REID_ON_NEW=1 FACE_RECONNECT=1 BODY_EVERY=5 REID_MISSING=1
# REID_MISSING (user 2026-12-04: one person sent as several presences, a chair as 6 people): a new person track also
# continues a MISSING (< 5 s) person by body vector, not only a LOST one (tracking_patch.py)
# BODY_EVERY=5 (user decision 2026-11-25): body vector on every 5th frame (V8 keeps <= 1/s per person) so every person has
# a recent body vector; MOT17: split people 14 -> 4, zone entry/exit 47/38% -> 51/49%; camera-process time 14 -> 25 ms/frame (crowd)
# FACE_RECONNECT (user decision 2026-11-25): a reappearing person continues its presence by face (tracking_patch.py;
# ChokePoint: people split 16 -> 1-5, wrong joins 0 in 3 runs with the missing-time limits)
# PLATE_CONFIRM_CONF: the C plate state stops re-reading a vehicle only at a read V8 may send alone (strict 0.88;
# t2_parity_patch.py A), so it never cuts V8's 2-read / single-read confirmation short

LABEL org.opencontainers.image.title="sentinel-cv-dls-integrate" \
      org.opencontainers.image.source="https://github.com/ApexFlo-Labs/sentry_cv" \
      org.opencontainers.image.revision="${SRC_COMMIT}" \
      org.opencontainers.image.description="Integrated DL Streamer CV runtime for Sentry V9" \
      io.apexfabric.image.role="cv-runtime" \
      io.apexfabric.contract.version="9.0" \
      io.apexfabric.contract.status="development" \
      io.apexfabric.multi-box.delivery.version="9.0" \
      io.apexfabric.delivery-agent.protocol.version="9.0" \
      io.apexfabric.face-enrollment.version="1.0" \
      io.apexfabric.hardware.profile="intel-285h" \
      io.apexfabric.max-configured-cameras="50" \
      io.apexfabric.models.delivery="baked-in" \
      io.apexfabric.engine="chandana-integrate9" \
      io.apexfabric.engine.source-commit="${SRC_COMMIT}" \
      io.apexfabric.v8-event-code.commit="b645c04" \
      io.apexfabric.runtime-supervisor.commit="b645c04"
WORKDIR /opt/dls-integrate
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["python3", "-u", "/opt/dls-integrate/runtime/dls_entrypoint.py"]
