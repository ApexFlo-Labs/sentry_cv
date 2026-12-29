#!/usr/bin/env python3
"""Wire the scene and clip rings into the V9 engine.
  engine (integrate9.py): scene tap in each camera source bin (after its tee, before the motion gate, like the fire
    branch) -> sin<n>/ssink<n> in the graph -> C ring writer (cscene.c, appended to the COPY of cgates.c);
    one extra model-server response queue per camera ("<camera>#scene") so the window thread never takes the camera
    loop's answers.
  camera event process (event_worker_shm.py): uses the explicit scene_windows binding to start window analysis.
The existing scene_search interval and event samplers stay independent.

    scene_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path

from patchlib import patch  # the shared exact-replacement helper


root = Path(sys.argv[1])
cg = root / "gatesc" / "cgates.c"
for _c in ("cscene.c", "cclip.c"):
    cg.write_text(cg.read_text(encoding="utf-8") + (Path(__file__).resolve().parent / _c).read_text(encoding="utf-8"),
                  encoding="utf-8")
    print(f"appended {_c} to {cg}")

E = "        if scene_windows.engine_enabled():\n"
patch(root / "integrate9.py", [
    ("\ndef main():\n    Gst.init(None)\n",
     "\nimport scene_windows  # scene_patch.py (SCENE_WINDOWS=1)\n\n\ndef main():\n"
     "    Gst.init(None)\n    scene_windows.ENGINE_V9 = True\n"),
    # graph (cameras at start and cameras added live): one scene sink per camera branch, next to its fire branch
    ("        return parts\n\n    parts = []\n",
     E + "            parts.append(scene_windows.sink_element(n))\n"
     "        return parts\n\n    parts = []\n"),
    # The compressed stream is split before the decoder for the clip ring.
    ("        desc = (f\"{_src} ! vapostproc name=srcpp",
     "        _src = scene_windows.clip_source(_src, cam)  # scene_patch.py\n"
     "        desc = (f\"{_src} ! vapostproc name=srcpp"),
    # source bin: the scene tap after the camera tee (before the motion gate)
    ("queue name=firetail leaky=downstream max-size-buffers=2\")\n",
     "queue name=firetail leaky=downstream max-size-buffers=2\" + scene_windows.source_tap(cam))\n"),
    ("        cam[\"t0\"], cam[\"seen\"] = time.time(), False\n",
     "        if scene_windows.wants(cam):\n"
     "            scene_windows.link_source(Gst, pipeline, cam, cg, drop_eos, log)\n"
     "        cam[\"t0\"], cam[\"seen\"] = time.time(), False\n"),
    ("        cam[\"bin\"].get_static_pad(\"fire\").unlink(cam[\"fsink\"])\n",
     "        cam[\"bin\"].get_static_pad(\"fire\").unlink(cam[\"fsink\"])\n"
     "        if cam[\"bin\"].get_static_pad(\"scene\") is not None:\n"
     "            cam[\"bin\"].get_static_pad(\"scene\").unlink(cam[\"ssink\"])\n"),
    ("        c[\"bin\"].get_static_pad(\"fire\").unlink(c[\"fsink\"])\n",
     "        c[\"bin\"].get_static_pad(\"fire\").unlink(c[\"fsink\"])\n"
     "        if c[\"bin\"].get_static_pad(\"scene\") is not None:\n"
     "            c[\"bin\"].get_static_pad(\"scene\").unlink(c[\"ssink\"])\n"),
    # cameras at start: the ring + its C writer
    ("LAY[\"ps\"], LAY[\"pb\"], LAY[\"js\"], LAY[\"jb\"], LAY[\"fs\"], LAY[\"fb\"])\n"
     "        sinkpad = lambda name: ctypes.c_void_p(hash(pipeline.get_by_name(",
     "LAY[\"ps\"], LAY[\"pb\"], LAY[\"js\"], LAY[\"jb\"], LAY[\"fs\"], LAY[\"fb\"])\n"
     + E + "            c[\"scene_shm\"], c[\"cscene\"] = scene_windows.engine_ring(cg, pipeline, c[\"n\"])\n"
     "        sinkpad = lambda name: ctypes.c_void_p(hash(pipeline.get_by_name("),
    # cameras added live: the branch is its own bin, so the scene sink is reached through a ghost pad; same ring
    ("        branch.add_pad(Gst.GhostPad.new(\"fire_sink\", branch.get_by_name(f\"fin{n}\").get_static_pad(\"sink\")))\n",
     "        branch.add_pad(Gst.GhostPad.new(\"fire_sink\", branch.get_by_name(f\"fin{n}\").get_static_pad(\"sink\")))\n"
     + E + "            branch.add_pad(Gst.GhostPad.new(\"scene_sink\", branch.get_by_name(f\"sin{n}\").get_static_pad(\"sink\")))\n"
     "            c[\"sceneq\"] = _Input(branch.get_static_pad(\"scene_sink\"))\n"),
    ("LAY[\"ps\"], LAY[\"pb\"], LAY[\"js\"], LAY[\"jb\"], LAY[\"fs\"], LAY[\"fb\"])\n"
     "        if os.getenv(\"PIX_ON_DEMAND\") == \"1\":\n            cg.creader_set_ondemand(c[\"creader\"], int(os.getenv(\"PIX_HELD\") or 16))  # her default",
     "LAY[\"ps\"], LAY[\"pb\"], LAY[\"js\"], LAY[\"jb\"], LAY[\"fs\"], LAY[\"fb\"])\n"
     + E + "            c[\"scene_shm\"], c[\"cscene\"] = scene_windows.engine_ring(cg, pipeline, n)\n"
     "        if os.getenv(\"PIX_ON_DEMAND\") == \"1\":\n            cg.creader_set_ondemand(c[\"creader\"], int(os.getenv(\"PIX_HELD\") or 16))  # her default"),
    # model server: a reply channel per camera for its window thread (cameras at start, cameras added live)
    ("os.path.expanduser(\"~/chandana_optimization/ov_cache\")}\n",
     "os.path.expanduser(\"~/chandana_optimization/ov_cache\")}\n"
     "    ms_paths[\"action\"] = f\"{SEC}/scene/openvino/videomae_small_ssv2_fp16/videomae_small_ssv2_fp16.xml\"\n"),
    ("    ms_responses = {c[\"name\"]: ctx.Queue() for c in cams}\n",
     "    ms_responses = {c[\"name\"]: ctx.Queue() for c in cams}\n"
     "    ms_responses.update(scene_windows.response_queues(ctx, cams))\n"),
    ("            ms_requests.put((\"__add__\", c[\"name\"], contract_glue.ConnReply(writer_end)))\n",
     "            ms_requests.put((\"__add__\", c[\"name\"], contract_glue.ConnReply(writer_end)))\n"
     "        if scene_windows.engine_enabled() and c[\"name\"] + \"#scene\" not in ms_responses:\n"
     "            reader_end, writer_end = ctx.Pipe(duplex=False)\n"
     "            ms_responses[c[\"name\"] + \"#scene\"] = contract_glue.ConnReply(reader_end)\n"
     "            ms_requests.put((\"__add__\", c[\"name\"] + \"#scene\", contract_glue.ConnReply(writer_end)))\n"),
    ("        for q in (c[\"inbox\"], ms_responses[c[\"name\"]]):  # leftovers meant for an old process\n",
     "        for q in (c[\"inbox\"], ms_responses[c[\"name\"]], *[ms_responses[k] for k in (c[\"name\"] + \"#scene\",) if k in ms_responses]):  # leftovers meant for an old process\n"),
    ("model_server=(ms_requests, ms_responses[c[\"name\"]]), model_info=model_info), FACE_INTERVAL",
     "model_server=(ms_requests, ms_responses[c[\"name\"]]), model_info=model_info,\n"
     "                                           **scene_windows.worker_paths(c, ms_requests, ms_responses)), FACE_INTERVAL"),
    ("                                                       model_info=model_info), FACE_INTERVAL, c[\"shm\"].name)\n",
     "                                                       model_info=model_info, **scene_windows.worker_paths(c, ms_requests, ms_responses)),\n"
     "                          FACE_INTERVAL, c[\"shm\"].name)\n"),
])

patch(root / "model_server.py", [
    ("KINDS = (\"body\", \"scene\", \"gait\", \"face\")",
     "import scene_windows  # scene_patch.py\nKINDS = (\"body\", \"scene\", \"gait\", \"face\")"),
    ("    served = {k: 0 for k in KINDS}\n",
     "    served = {k: 0 for k in KINDS}\n    action_unavailable = False\n"),
    ("        queues[kind].start_async({0: tensor}, (cam, rid))\n",
     "        if kind == \"action\":\n"
     "            if kind not in queues and not action_unavailable:\n"
     "                try:\n"
     "                    action_device = scene_windows.ACTION_DEVICE\n"
     "                    if action_device.upper().split(\".\")[0] not in (\"GPU\", \"NPU\"):\n"
     "                        raise ValueError(\"action model requires an explicit GPU or NPU device\")\n"
     "                    model = core.read_model(paths[kind])\n"
     "                    model.reshape([1, 16, 3, 224, 224])\n"
     "                    compiled[kind] = core.compile_model(model, action_device)\n"
     "                    action_queue = ov.AsyncInferQueue(compiled[kind], 4)\n"
     "                    action_queue.set_callback(done)\n"
     "                    queues[kind] = action_queue\n"
     "                    served[kind] = 0\n"
     "                except Exception as exc:\n"
     "                    action_unavailable = True\n"
     "                    print(f\"action model unavailable: {exc}\", flush=True)\n"
     "            if action_unavailable:\n"
     "                responses[cam].put((rid, None))\n"
     "                continue\n"
     "            tensor = scene_windows.action_input(tensor)\n"
     "        queues[kind].start_async({0: tensor}, (cam, rid))\n"),
])

patch(root / "event_worker_shm.py", [
    ("    secondary_policy = os.getenv(\"POLICY_SECONDARY_RATE\") == \"1\"\n    id_models = (v8.body, v8.gait, v8.scene)\n",
     "    secondary_policy = os.getenv(\"POLICY_SECONDARY_RATE\") == \"1\"\n"
     "    import scene_windows  # scene_patch.py\n"
     "    scene_worker = scene_windows.configure_worker(None, name, paths, v8)\n"
     "    v8.scene = scene_windows.scene_search_model(v8, v8.scene)\n"
     "    from pipeline.v8_events import utc as _scene_utc\n"
     "    id_models = (v8.body, v8.gait, v8.scene)\n"),
    ("                    _status.camera_status(message[1], message[2], session)\n",
     "                    _status.camera_status(message[1], message[2], session)\n"
     "                    scene_windows.stream_status(scene_worker, v8, message[1])\n"),
    # Main loop owns the delivery connection.
    ("        newest = int(H[0])\n        if newest > last_main:\n",
     "        scene_windows.emit(scene_worker, v8, _scene_utc, int(H[100]))\n"
     "        newest = int(H[0])\n        if newest > last_main:\n"),
    ("    del H\n",
     "    if scene_worker is not None:\n"
     "        scene_worker.stop()\n"
     "        scene_windows.emit(scene_worker, v8, _scene_utc)\n"
     "    del H\n"),
])
