"""V9-hos (design 5.2, 8.4, 8b): the shared model server gets two more kinds, "fall_pose" (YOLO11n-pose) and "staff"
(MobileNetV3 staff classifier), compiled at start on FALL_POSE_DEVICE / STAFF_DEVICE (default MODEL_SERVER_DEVICE,
GPU or NPU only). Their requests never wait: a full queue replies (rid, None) at once (hos_models.submit_or_skip) and
is counted, so a burst of hospital work never delays other cameras or kinds. Applied after restart_channels_patch.py.
    python3 hospital_models_patch.py <integrate dir>"""
import sys
from pathlib import Path

from patchlib import patch

COMPILE = [(
    "    ready.put(info)\n"
    "    served = {k: 0 for k in KINDS}\n",
    "    import contextlib  # hospital_models_patch.py: fall_pose + staff, own devices, never on the CPU\n"
    "    import hos_models\n"
    "    for kind, hos_device in zip(hos_models.KINDS, hos_models.check_devices(device)):\n"
    "        compiled[kind] = core.compile_model(core.read_model(paths[kind]), hos_device)\n"
    "        info[kind] = [int(d) for d in compiled[kind].input(0).shape]\n"
    "        hos_queue = ov.AsyncInferQueue(compiled[kind], 4)\n"
    "\n"
    "        def hos_done(request, userdata, shape=hos_models.SERVER_OUTPUT[kind]):  # pose: only the kept rows\n"
    "            cam, rid = userdata\n"
    "            try:  # the camera's line may be gone (process killed); never break the server\n"
    "                responses[cam].put((rid, shape(np.array(request.get_output_tensor(0).data, copy=True))))\n"
    "            except (OSError, ValueError, KeyError):\n"
    "                pass\n"
    "        hos_queue.set_callback(hos_done)\n"
    "        queues[kind] = hos_queue\n"
    "        print(f\"{time.strftime('%T')} model server: {kind} on {hos_device}\", flush=True)\n"
    "    skipped = {k: 0 for k in hos_models.KINDS}\n"
    "    ready.put(info)\n"
    "    served = {k: 0 for k in (*KINDS, *hos_models.KINDS)}\n")]
SUBMIT = [(
    "        queues[kind].start_async({0: tensor}, (cam, rid))\n"
    "        served[kind] += 1\n",
    "        if kind in hos_models.KINDS:  # hospital_models_patch.py: never wait for a busy model (lock already held)\n"
    "            tensor = hos_models.SERVER_INPUT[kind](tensor)\n"
    "            if hos_models.submit_or_skip(queues[kind], contextlib.nullcontext(), tensor, (cam, rid),\n"
    "                                         lambda r, d: responses[cam].put((r, d))):\n"
    "                served[kind] += 1\n"
    "            else:\n"
    "                skipped[kind] += 1\n"
    "        else:\n"
    "            queues[kind].start_async({0: tensor}, (cam, rid))\n"
    "            served[kind] += 1\n"), (
    "            print(f\"{time.strftime('%T')} model server: served {served}\", flush=True)\n",
    "            print(f\"{time.strftime('%T')} model server: served {served} skipped {skipped}\", flush=True)\n")]
PATHS = [(
    '    ms_paths["action"] = f"{SEC}/scene/openvino/videomae_small_ssv2_fp16/videomae_small_ssv2_fp16.xml"\n',
    '    ms_paths["action"] = f"{SEC}/scene/openvino/videomae_small_ssv2_fp16/videomae_small_ssv2_fp16.xml"\n'
    '    ms_paths["fall_pose"] = os.path.join(HERE, "models", "hospital", "yolo11n-pose.xml")  # hospital_models_patch.py\n'
    '    ms_paths["staff"] = os.path.join(HERE, "models", "hospital", "staffclassifier.xml")\n')]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "model_server.py", COMPILE + SUBMIT)
    patch(root / "integrate9.py", PATHS)
