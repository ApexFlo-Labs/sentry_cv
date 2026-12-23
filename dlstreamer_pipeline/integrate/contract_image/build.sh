#!/bin/bash
# Builds localhost/sentinel-cv-dls-integrate:<TAG> from this repo's integrate pipeline (the commit checked out, clean)
# + the V8 contract runtime supervisor (runtime/, sentry_cv commit b645c04, unchanged) + contract glue (this folder).
#   ./build.sh                       (TAG=v1, work folder WORK_DIR=~/Documents/dls-contract-image-work)
# Build context, copied base-image libraries and IMAGE_ID go to WORK_DIR, not into the repo.
set -euo pipefail
cd "$(dirname "$0")"
B=$PWD
REPO=$(git -C "$B" rev-parse --show-toplevel)
W=${WORK_DIR:-$HOME/Documents/dls-contract-image-work}; mkdir -p "$W"
C=$W/context; S=$W/sysroot
HEAD_COMMIT=$(git -C "$REPO" rev-parse HEAD)
SRC_COMMIT=${SRC_COMMIT:-$HEAD_COMMIT}
BASE=ghcr.io/kiranmaibattu-cyber/sentinel-cv-runtime@sha256:f82000d80084517537a5b014e8228f48815e47962f0ff9fd31002acb448e4718
TAG=${TAG:-v1}
IMAGE=localhost/sentinel-cv-dls-integrate:$TAG
# 2026-12-04: no silent fallback to the base image's old GPU stack (25.18). A build without GPU_DEBS crashed every
# worker at startup ("longjmp causes uninitialized stack frame", exit -11). GPU_DEBS=none builds on the base stack on purpose.
[ -n "${GPU_DEBS:-}" ] || { echo "GPU_DEBS not set: give the folder with the pinned .debs (gpu_debs.sha256), or GPU_DEBS=none for the base image's GPU stack"; exit 1; }
# V9-hos: the pose and staff model files are not in git; HOS_MODELS=<folder> holds exactly the files pinned in hospital_models.sha256
[ -n "${HOS_MODELS:-}" ] || { echo "HOS_MODELS not set: give the folder with the hospital model files (hospital_models.sha256)"; exit 1; }
(cd "$HOS_MODELS" && grep -v '^#' "$B/hospital_models.sha256" | sha256sum -c --quiet) || { echo "HOS_MODELS does not match hospital_models.sha256"; exit 1; }
# every switch the image sets must reach the engine (its environment allow-list), or it is silently off (2026-12-04)
python3 "$B/tests/check_env_allowlist.py" "$B" | grep -v "^note" || true
python3 "$B/tests/check_env_allowlist.py" "$B" > /dev/null || { echo "image switch not passed to the engine (see FAIL above)"; exit 1; }

echo "== 1. her code at $SRC_COMMIT, her layout (setup_layout.sh) under /opt/dls-integrate/home/chandana_optimization"
rm -rf "$C"; mkdir -p "$C/dls/home/chandana_optimization"
R=$C/dls/home/chandana_optimization
PATHS="dlstreamer_pipeline/integrate edge_app models/traffic-v11 models/surveillance models/scene"
[ "$HEAD_COMMIT" = "$SRC_COMMIT" ] || { echo "checkout is not at $SRC_COMMIT"; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain -- $PATHS)" ] || { echo "checkout has local changes in $PATHS"; exit 1; }
(cd "$REPO" && git lfs fsck --pointers >/dev/null 2>&1 || true)
if grep -rlI "^version https://git-lfs" $(printf "$REPO/%s " $PATHS) --include=*.bin --include=*.onnx | grep -q .; then
  echo "LFS pointers in the checkout: run git lfs pull in $REPO"; exit 1; fi
(cd "$REPO" && tar cf - --exclude=__pycache__ $PATHS) | tar -x -C "$C"   # clean checkout at SRC_COMMIT (with LFS content)
I=$C/dlstreamer_pipeline/integrate
mkdir -p "$R/integrate" "$R/group_ingest/secmodels"
(cd "$I" && tar cf - --exclude=./group_ingest --exclude=./contract_image --exclude=./run --exclude=./tools_int8 --exclude=./ufd --exclude='./run_*.sh' \
   --exclude=./mock_agent.py --exclude=./loadgen.py --exclude=./cpu_sample.sh --exclude=./setup_layout.sh .) | (cd "$R/integrate" && tar xf -)
(cd "$I/group_ingest" && tar cf - .) | (cd "$R/group_ingest" && tar xf -)
cp -r "$C/edge_app" "$R/group_ingest/edge_app"
# V9-hos: no smoke_fire model (fire/smoke removed; hospital_fire_off_patch.py)
for d in traffic-v11 surveillance scene; do cp -r "$C/models/$d" "$R/group_ingest/secmodels/"; done
find "$R/group_ingest" -name "smoke_fire*" -delete   # V9-hos: no fire/smoke model or model-proc in the image
ln -s /tmp/sentinel/ov_cache "$R/ov_cache"           # her OpenVINO cache path -> writable /tmp/sentinel
sed -i "s#/home/admin1/chandana_optimization#/opt/dls-integrate/home/chandana_optimization#g" "$R/group_ingest/app/test_nomux.json"
mkdir -p "$R/integrate/models/hospital"   # V9-hos: pose + staff models (pinned, from HOS_MODELS)
grep -v '^#' "$B/hospital_models.sha256" | while read -r _ f; do cp "$HOS_MODELS/$f" "$R/integrate/models/hospital/"; done
rm -rf "$C/dlstreamer_pipeline" "$C/edge_app" "$C/models"

echo "== 2. contract glue (copies only; every edit must match exactly once)"
cp "$B/contract_glue.py" "$B/motion_gate.py" "$B/face_gate.py" "$B/scene_windows.py" "$B/usecase_gates.py" \
   "$B/face_profile.py" "$B/enrollment_handoff.py" "$R/integrate/"
cp "$B/hos_models.py" "$B/fall_rules.py" "$B/staff_vote.py" "$B/hos_worker.py" "$B/hospital.py" "$R/integrate/"   # V9-hos: fall + staff
python3 "$B/apply_contract_patch.py" "$R/integrate"
python3 "$B/t2_parity_patch.py" "$R/integrate"   # T2 parity functions (user decision 2026-11-24)
python3 "$B/face_patch.py" "$R/integrate"        # WHENet pose + clear-face gate (user decision 2026-11-24)
python3 "$B/orig_pixels_patch.py" "$R/integrate" # crops from the original NV12 frame, crop area only (user decision 2026-11-24)
python3 "$B/anpr_patch.py" "$R/integrate"        # ANPR like the face path: plate + OCR C step on NV12 crops (user decision 2026-11-25)
python3 "$B/tracking_patch.py" "$R/integrate"    # tracking test switches: TRACKER_TYPE, REID_ON_NEW (defaults unchanged)
python3 "$B/line_cross_patch.py" "$R/integrate"  # line crossing with hysteresis: slow crossings no longer lost (user 2026-12-06)
python3 "$B/scene_patch.py" "$R/integrate"       # scene windows: small-frame ring + windows, SCENE_WINDOWS=1 (user decision 2026-12-01)
python3 "$B/usecase_patch.py" "$R/integrate"     # use-case gates: fire/plates/faces/scene only when the camera's use case is on (live)
python3 "$B/shutdown_patch.py" "$R/integrate"    # clean stop: C on-demand frame threads stopped before the graph goes to NULL
python3 "$B/live_models_patch.py" "$R/integrate"  # use-case model changes applied live in the camera process (no restart)
python3 "$B/lazy_pixels_patch.py" "$R/integrate"  # a frame no longer held by the engine costs its pictures, not its events
python3 "$B/review_fixes_patch.py" "$R/integrate" # whole-pipeline review fixes 2026-12-09 (F2-F26, B2-B9)
python3 "$B/v9_wire_patch.py" "$R/integrate"      # V9 wire fields and native face profile, applied after the V8 patches
python3 "$B/v9_delivery_patch.py" "$R/integrate"  # V9 queue pressure, status writes and enrollment delivery deadline
python3 "$B/restart_channels_patch.py" "$R/integrate"  # each camera event process: own model-server request and reply lines (C8 fix 2026-12-22)
python3 "$B/hospital_models_patch.py" "$R/integrate"   # V9-hos: fall_pose + staff kinds in the shared model server (never wait, never CPU)
python3 "$B/hospital_usecases_patch.py" "$R/integrate" # V9-hos: fall + staff use cases (own #hos line, rules, events)
python3 "$B/hospital_fire_off_patch.py" "$R/integrate" # V9-hos: fire/smoke removed (no model, no inference)
python3 "$B/fast_stall_restart_patch.py" "$R/integrate"  # V9-hos: restart 20 s after a GPU hang instead of 60 s (user 2026-12-23)
# Code the image never runs (review 2026-12-09: nothing imports it; the only dynamic loader, contract_glue.child, starts
# model_server / handoff_host / event_worker_shm). Left out of the image; the build stops if anything still imports it.
UNUSED="runtime_supervisor sysmon v8code/pipeline/multi_camera_gst v8code/pipeline/dls_secondary v8code/pipeline/tracking
        v8code/pipeline/analytics v8code/pipeline/vehicle_crossings v8code/pipeline/ocr_stabilizer v8code/pipeline/motion_gate
        v8code/pipeline/surface_stream v8code/pipeline/output_sinks"
for f in $UNUSED; do
  [ -f "$R/integrate/$f.py" ] || { echo "unused file $f.py not found (her code changed?)"; exit 1; }
  rm "$R/integrate/$f.py"
done
for f in $UNUSED; do  # after all are gone: nothing left may import one (v8code modules by their package path)
  m=$(basename "$f")
  case "$f" in v8code/pipeline/*) pat="^\\s*(from|import)\\s+[^#]*pipeline\\.$m\\b|^\\s*from \\.$m import|^\\s*from (pipeline|\\.) import [^#]*\\b$m\\b" ;;
                *) pat="^\\s*(from|import)\\s+$m\\b" ;; esac
  if grep -rnE "$pat" "$R/integrate" "$R/group_ingest" --include=*.py; then echo "removed $f.py is still imported (above)"; exit 1; fi
done
echo "left out of the image: $(echo $UNUSED | wc -w) unused files"
mkdir -p "$C/dls/worker-root/services/worker" "$C/dls/runtime"
cp "$B/worker_root/services/worker/stream_fleet_openvino.py" "$C/dls/worker-root/services/worker/"
cp -r "$B/runtime/traffic_pilot_runtime" "$B/runtime/image_schema_v9_hos" "$B/dls_entrypoint.py" "$C/dls/runtime/"  # V9-hos contract
ln -s image_schema_v9_hos "$C/dls/runtime/image_schema"
cp "$B/enrollment_manager.py" "$B/enrollment_handoff.py" "$B/face_gate.py" "$B/face_profile.py" "$C/dls/runtime/"
mkdir -p "$C/dls/runtime/enrollment"
cp "$B"/enrollment/*.py "$C/dls/runtime/enrollment/"
for model in group_ingest/secmodels/traffic-v11/face/openvino/{scrfd_500m.onnx,adaface_ir101_int8.xml,adaface_ir101_int8.bin} \
             integrate/models/whenet_fp16.{xml,bin}; do
  [ -s "$R/$model" ] || { echo "missing enrollment model: $model"; exit 1; }
done
(cd "$C/dls" && sha256sum \
    home/chandana_optimization/group_ingest/secmodels/traffic-v11/face/openvino/adaface_ir101_int8.{xml,bin} \
    home/chandana_optimization/integrate/gatesc/cgates.c runtime/face_gate.py runtime/enrollment/faces.py \
    runtime/face_profile.py) > "$C/dls/FACE_PROFILE_SHA256SUMS"

echo "== 3. C parts (her build scripts' commands) against the base image's own libraries"
if [ ! -f "$S/.done" ]; then
  rm -rf "$S"; mkdir -p "$S"
  podman run --rm --network=none --entrypoint tar "$BASE" -chf - /opt/intel/dlstreamer/gstreamer/lib/libgstanalytics-1.0.so.0 \
     /opt/intel/dlstreamer/gstreamer/lib/libgstvideo-1.0.so.0 /opt/intel/dlstreamer/gstreamer/lib/libgstreamer-1.0.so.0 \
     /opt/intel/dlstreamer/gstreamer/lib/libgstbase-1.0.so.0 /opt/intel/dlstreamer/gstreamer/lib/libgstanalytics-1.0.so.0 \
     /usr/include/openvino /usr/lib/libopenvino_c.so.2026.2.0 /usr/lib/libopenvino.so.2026.2.0 \
     /lib/x86_64-linux-gnu/libgobject-2.0.so.0 /lib/x86_64-linux-gnu/libglib-2.0.so.0 /lib/x86_64-linux-gnu/libva.so.2 \
     2>/dev/null | tar -x -C "$S"
  ln -sf libopenvino_c.so.2026.2.0 "$S/usr/lib/libopenvino_c.so"; touch "$S/.done"
fi
L=$S/opt/intel/dlstreamer/gstreamer/lib; X=$S/lib/x86_64-linux-gnu
LP="-Wl,-rpath-link,$L -Wl,-rpath-link,$S/usr/lib -Wl,-rpath-link,$X"
( cd "$R/integrate/gatesc"
  gcc -O2 -Wall -shared -fPIC -I"$S/usr/include" -o cgates.so cgates.c -Wl,--no-undefined $LP "$S/usr/lib/libopenvino_c.so" \
      "$L/libgstanalytics-1.0.so.0" "$L/libgstvideo-1.0.so.0" "$L/libgstreamer-1.0.so.0" "$X/libgobject-2.0.so.0" "$X/libglib-2.0.so.0" -lm
  rm -f cgates_record.c )   # test only
( cd "$R/group_ingest/app"
  gcc -O2 -Wall -shared -fPIC -o strip_meta.so strip_meta.c -Wl,--no-undefined $LP "$L/libgstreamer-1.0.so.0" "$X/libgobject-2.0.so.0" "$X/libglib-2.0.so.0" )
for so in "$R/integrate/gatesc/cgates.so" "$R/group_ingest/app/strip_meta.so"; do
  need=$(objdump -T "$so" | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1); echo "built $(basename $so), newest glibc symbol $need (image has 2.39)"
done

echo "== 4. image $IMAGE"
cp "$B/Dockerfile" "$C/"
mkdir -p "$C/gpu-debs"   # GPU_DEBS=<folder>: install exactly the .debs pinned in gpu_debs.sha256 (newer Intel GPU stack)
# GPU_DEBS_LIST=<sha256 list> (default gpu_debs.sha256): another pinned set, e.g. gpu_drivers/packages.sha256 (her
# argus-2 set; "sum pool/path" lines, files fetched by gpu_drivers/fetch_debs.sh) for a driver comparison build
LIST="${GPU_DEBS_LIST:-$B/gpu_debs.sha256}"
if [ "$GPU_DEBS" != none ]; then
  grep -v '^#' "$LIST" | while read -r s f; do echo "$s  $(basename "$f")"; done > "$C/gpu-debs.list"
  (cd "$GPU_DEBS" && sha256sum -c --quiet "$C/gpu-debs.list") || { echo "GPU_DEBS does not match $LIST"; exit 1; }
  while read -r _ f; do cp "$GPU_DEBS/$f" "$C/gpu-debs/"; done < "$C/gpu-debs.list"
  rm -f "$C/gpu-debs.list"
  echo "GPU stack: $(ls "$C/gpu-debs" | wc -l) pinned .debs from $GPU_DEBS"
fi
echo "$SRC_COMMIT" > "$C/dls/SOURCE_COMMIT"
( cd "$C/dls" && find . -type f ! -name "*.so" ! -name "*.pyc" ! -name SOURCE_SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum ) > "$C/dls/SOURCE_SHA256SUMS"
podman build --network=none --build-arg BASE="$BASE" --build-arg SRC_COMMIT="$SRC_COMMIT" -t "$IMAGE" "$C"
podman image inspect "$IMAGE" --format '{{.Id}}' | tee "$W/IMAGE_ID"
echo "BUILD DONE $IMAGE"
