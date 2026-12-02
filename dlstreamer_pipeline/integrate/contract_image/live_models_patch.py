#!/usr/bin/env python3
"""Use cases switched live in the camera process too (user request 2026-12-01: 'why restart').

Before: a revision that changed a camera's embedding profiles (body, gait, SigLIP2, face) restarted that camera's event
process (a few seconds without events, every presence restarted). The models are shared by the model server, so the
camera process only holds light handles: a revision now switches them on/off LIVE in the same process -
  body / gait / SigLIP2 handles on or off, the face path built (pose model loaded once) or dropped,
  the scene windows started / stopped / given the new interval (scene_windows.reconfigure).
The engine restarts a camera's event process only when its source or fps changes (as before).
Applied after shutdown_patch.py; every replacement must match exactly once, or the build stops.

    live_models_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path


def patch(path, edits):
    text = path.read_text(encoding="utf-8")
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            sys.exit(f"PATCH FAILED {path.name}: expected 1 match, found {n}:\n{old}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"patched {path} ({len(edits)} edits)")


root = Path(sys.argv[1])
patch(root / "event_worker_shm.py", [
    ("    if paths.get(\"model_server\") is not None:  # ONE shared copy of our models answers her classes' model calls (model_server.py)\n",
     "    _live_models = None  # live_models_patch.py: every shared-model handle, switched by the use cases\n"
     "    if paths.get(\"model_server\") is not None:  # ONE shared copy of our models answers her classes' model calls (model_server.py)\n"),
    ("        body, scene, gait = make_extractors(name, requests_q, response_q, paths[\"model_info\"])\n",
     "        body, scene, gait = make_extractors(name, requests_q, response_q, paths[\"model_info\"])\n"
     "        _live_models = {\"transreid-ssl-v18.1\": body, \"siglip2-base-v1\": scene, \"gaitbase-v18.1\": gait}\n"),
    ("                    v8.reconfigure(config)\n                    _status.telemetry.use_case_catalog",
     "                    v8.reconfigure(config)\n"
     "                    if _live_models is not None:  # live_models_patch.py: models follow the use cases, no restart\n"
     "                        _p = {p for b in v8.bindings for p in b.get(\"embedding_profile_ids\") or []}\n"
     "                        v8.body = _live_models[\"transreid-ssl-v18.1\"] if \"transreid-ssl-v18.1\" in _p else None\n"
     "                        v8.gait = _live_models[\"gaitbase-v18.1\"] if \"gaitbase-v18.1\" in _p else None\n"
     "                        v8.scene = _live_models[\"siglip2-base-v1\"] if \"siglip2-base-v1\" in _p else None\n"
     "                        if \"adaface-ir101-v18.1\" in _p and face_pipeline is None:\n"
     "                            face_extractor = DlsFaceExtractor(paths[\"pose\"])\n"
     "                            face_extractor.warmup()\n"
     "                            face_pipeline = FaceSamplePipeline(name, deployment_id, face_extractor, config, enable_legacy_delivery=False)\n"
     "                        elif \"adaface-ir101-v18.1\" not in _p:\n"
     "                            face_pipeline = None\n"
     "                        scene_worker = scene_windows.reconfigure(scene_worker, name, paths, v8.bindings, v8.zones)\n"
     "                        if scene_worker is not None:  # windows replace her scene samples\n"
     "                            v8.scene = None\n"
     "                        id_models = (v8.body, v8.gait, v8.scene)\n"
     "                        v8._gait_store = v8.gait\n"
     "                        print(f\"{time.strftime('%T')} {name}: models now (live): body {v8.body is not None}, gait \"\n"
     "                              f\"{v8.gait is not None}, scene samples {v8.scene is not None}, faces {face_pipeline is not None}, \"\n"
     "                              f\"scene windows {scene_worker is not None}\", flush=True)\n"
     "                    _status.telemetry.use_case_catalog"),
])
patch(root / "integrate9.py", [
    # only a new source or fps restarts the camera process: profile changes AND analytics-family changes (removing
    # person_identity / scene_search drops their families) are applied live - the camera process reads only
    # analytics.v8_events and switches its models itself (measured 2026-12-01: R2 still restarted on the family rule)
    ("            restart = (source_changed or _profiles(config) != _profiles(c[\"config\"])\n"
     "                       or set(config[\"analytics\"]) != set(c[\"config\"][\"analytics\"]))\n",
     "            restart = source_changed  # live_models_patch.py: use-case changes are applied live by the camera process\n"),
])
