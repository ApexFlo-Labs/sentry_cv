"""Camera worker for the V8 supervisor (traffic_pilot_runtime/solution_image_entrypoint.py, unchanged).

The supervisor always starts <repo_root>/services/worker/stream_fleet_openvino.py; in this image that is this shim.
It starts Chandana's engine (integrate9.py, contract-glued copy) in the same process (exec, so the supervisor's
pid and stop handling stay correct), with the environment her measured runs used: `env -i` + DL Streamer's
setup_dls_env.sh + her switches (run_best20.sh / run_full9.sh / run_integrate.sh) + the supervisor's contract variables.
"""
import json
import os
import re
import resource
import sys

ROOT = os.environ["DLS_INTEGRATE_ROOT"]  # .../chandana_optimization (her layout, setup_layout.sh)
# The warehouse launcher supplies a persistent queue for saved-photo recognition.
engine_file = "integrate9_passages.py" if os.getenv("SENTINEL_PLATE_JOB_DIR") else "integrate9.py"
ENGINE = os.path.join(ROOT, "integrate", engine_file)
GENERATED = os.environ.get("APEXFABRIC_GENERATED_DIR", "/tmp/sentinel/generated")

# supervisor -> worker (V8 contract runtime) and delivery
PASS = ["SENTINEL_ENTRY_FACES_ONLY", "SENTINEL_GATE_SNAP_FALLBACK",
        "SENTINEL_PLATE_JOB_DIR", "SENTINEL_FACE_REVIEW_DIR", "CAMERAS_FILE", "APEXFABRIC_CAMERA_READY_DIR", "APEXFABRIC_WORKER_STOP_FILE", "APEXFABRIC_STATE_ROOT",
        "APEXFABRIC_GENERATED_DIR", "SNAPSHOT_ROOT", "SENTINEL_DELIVERY_AGENT_SOCKET", "SENTINEL_CV_HANDOFF_STATUS_PATH",
        "SENTINEL_TELEMETRY_INTERVAL_SECONDS", "ANALYTICS_EVENT_LOG_PATH", "EDGE_ID", "TZ",
        # her final switches (image ENV, see Dockerfile)
        "HANDOFF_PROCESS", "HANDOFF_QUEUE", "FACE_ENROLLMENT", "ENROLL_HANDOFF_SOCKET", "PIX_VIA_MAP", "CFACES", "POLICY_OURS", "PIX_JPEG", "PIX_JPEG_OD",
        "PIX_ON_DEMAND", "PIX_LAZY", "PIX_HELD", "REGION_DECODE", "PKG_SHM", "VEH_MODEL", "CPU_OPT", "CPU_OPT_THREADS",
        "SCENE_DEVICE", "BODY_DEVICE", "GAIT_DEVICE", "HEAD_POSE_DEVICE", "WARMUP_S", "T_GAIT_SCALE", "SEC_NATIVE",
        # option A plate path (README "Plates inside the graph"); not set in the image, so its behaviour is unchanged
        "SENTINEL_ANPR_PHOTO_RETRY", "PLATE_INLINE", "PLATE_SELECT", "PLATE_VEH_MIN_W", "PLATE_PREPROC", "PLATE_NIREQ", "OCR_NIREQ", "PLATE_INTERVAL",
        "PLATE_C_EVERY", "PLATE_STATE", "PLATE_STABLE_S", "PLATE_CONFIRM_CONF", "PLATE_CHANGE", "PLATE_CHANGE_MOVE",
        "PLATE_CHANGE_GROW", "PLATE_CHANGE_MAX_S", "FACE_INTERVAL", "FIRE_DEVICE",
        # OpenCV image preparation (plate/OCR/fire crops) on the CPU, not OpenCL on the GPU (as T2; image ENV
        # OPENCV_OPENCL_RUNTIME=disabled): with OpenCL, GPU load gave CL_OUT_OF_RESOURCES aborts of the engine (2026-11-24)
        "OPENCV_OPENCL_RUNTIME", "OCR_PREPROC", "PLATE_C", "MOTION_GATE", "ORIG_PIXELS", "TRACKER_TYPE", "REID_ON_NEW", "REID_INTERVAL", "FACE_RECONNECT", "FACE_MATCH", "FACE_HOLD_S", "BODY_EVERY", "REID_MISSING", "REID_DEBUG",
        # scene windows (scene_windows.py; user decisions 2026-12-01), off unless SCENE_WINDOWS=1
        "SCENE_WINDOWS", "SCENE_WINDOW_S", "SCENE_FPS", "SCENE_SIGLIP_N", "SCENE_SLOTS", "SCENE_ACTION", "SCENE_ACTION_DEVICE", "SCENE_HEIGHT", "SCENE_QUIET_S",
        "SCENE_CHANGE", "SCENE_CHANGE_PIXEL", "SCENE_CHANGE_AREA", "SCENE_CLIPS", "SCENE_CLIP_RULE", "SCENE_CLIP_SIM", "SCENE_CLIP_ACTION", "SCENE_CLIP_MAX_GAP_S", "SCENE_SETTLE",
        "USECASE_GATES"]  # use-case gates (usecase_gates.py), on unless 0  # MOTION_GATE=0: motion gate off (test)  # OCR_PREPROC: OCR crop preparation (orig_pixels_patch.py)
# DL Streamer 2026.2 setup_dls_env.sh (Ubuntu branch), as her runs sourced it
DLS = {
    "LIBVA_DRIVER_NAME": "iHD", "GST_VA_ALL_DRIVERS": "1", "LIBVA_DRIVERS_PATH": "/usr/lib/x86_64-linux-gnu/dri",
    "GST_PLUGIN_PATH": "/opt/intel/dlstreamer/lib:/opt/intel/dlstreamer/gstreamer/lib/gstreamer-1.0:/opt/intel/dlstreamer/gstreamer/lib/",
    "LD_LIBRARY_PATH": "/opt/intel/dlstreamer/gstreamer/lib:/opt/intel/dlstreamer/lib:/opt/intel/dlstreamer/lib/gstreamer-1.0:/usr/lib:"
                       "/usr/local/lib/gstreamer-1.0:/usr/local/lib:/opt/opencv:/opt/rdkafka:/opt/librealsense",
    "PATH": "/opt/intel/dlstreamer/gstreamer/bin:/opt/intel/dlstreamer/bin:/usr/local/bin:/usr/bin:/bin",
    "PYTHONPATH": "/opt/intel/dlstreamer/gstreamer/lib/python3/dist-packages:/opt/intel/dlstreamer/python",
    "GI_TYPELIB_PATH": "/opt/intel/dlstreamer/gstreamer/lib/girepository-1.0:/opt/intel/dlstreamer/lib/girepository-1.0:"
                       "/usr/lib/x86_64-linux-gnu/girepository-1.0",
}


def validate_model_devices(env):
    """Reject overrides that could select a CPU inference device."""
    for name in ("SCENE_DEVICE", "SCENE_ACTION_DEVICE", "BODY_DEVICE", "GAIT_DEVICE",
                 "HEAD_POSE_DEVICE", "FIRE_DEVICE"):
        value = env.get(name)
        if value is not None and not re.fullmatch(r"(GPU|NPU)(?:\.[0-9]+)?", value, re.IGNORECASE):
            raise ValueError(f"{name} must select a GPU or NPU device")


def main():
    env = {k: os.environ[k] for k in PASS if os.environ.get(k) is not None}
    validate_model_devices(env)
    cache = os.path.join(os.path.dirname(GENERATED.rstrip("/")) or "/tmp/sentinel", "ov_cache")  # target of ROOT/ov_cache
    os.makedirs(cache, exist_ok=True)
    os.makedirs(GENERATED, exist_ok=True)
    # Secondary branch (plates + OCR) camera list, generated from the supervisor's cameras instead of her 20-camera
    # test file; 1920x1080 is what her gates were measured with (only used with SEC_NATIVE=0: sec_gates.py then scales by 640/width).
    cameras = json.load(open(os.environ["CAMERAS_FILE"], encoding="utf-8"))["cameras"]
    ingest = {"cameras": [{"name": c["camera_id"], "url": "", "width": 1920, "height": 1080} for c in cameras],
              "models_dir": os.path.join(ROOT, "group_ingest", "models"), "procs_dir": os.path.join(ROOT, "group_ingest"),
              "max_group_size": 1, "frozen_after_s": 60, "min_free_gb": 5, "publish": {"method": "null"}}
    ingest_path = os.path.join(GENERATED, "ingest_config.json")
    with open(ingest_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(ingest, f)
    os.replace(ingest_path + ".tmp", ingest_path)

    env.update(DLS)
    env.update(HOME=os.environ["HOME"], USER="apexruntime", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               GST_REGISTRY=os.path.join(GENERATED, "gst-registry.bin"), INGEST_CONFIG=ingest_path, OV_CACHE_DIR=cache,
               XDG_CACHE_HOME=os.path.join(os.path.dirname(GENERATED.rstrip("/")), "cache"),
               TMPDIR=os.path.join(os.path.dirname(GENERATED.rstrip("/")), "tmp"))  # read-only root: temp files in /tmp/sentinel
    os.makedirs(env["TMPDIR"], exist_ok=True)
    os.chdir(os.path.dirname(ENGINE))
    sys.stdout.flush()
    # No core files: a crash of the engine (or one of its processes) wrote 5-6 GB cores to the host through apport
    # and filled its disk (.64, 2026-11-19). Inherited by the engine and all its child processes.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.execve("/usr/bin/python3", ["/usr/bin/python3", "-u", "-s", ENGINE, os.environ["CAMERAS_FILE"], "0"], env)


if __name__ == "__main__":
    main()
