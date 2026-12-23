# V9-hos migration changes (from V9)

1. Use contract marker `sentry-v9-hos` in desired state; message `schema_version` stays `9.0`.
2. Remove `fire_smoke` from the hospital deployment's app catalog; stop expecting fire/smoke outputs.
3. Add `fall_detection` (with optional bed zones) and `staff_classification` to the app catalog.
4. Accept `fall_detected` / `fall_recovered` outputs and the optional `role` / `role_confidence` fields.

## V9 migration changes (unchanged)

1. Version every boundary 9.0: schemas, examples, desired-state marker, image
   capabilities, tokens, acknowledgements, local agent protocol/routes, ingest
   routes, delivery modes, database constraints, and deployment validation.
2. Add `scene_windows` to the deployment use-case catalog as an independent
   full-frame or zone binding. Preserve `scene_search` samples. Resolve defaults
   before validating and recording each revision: optional duration 4 s, four
   semantic samples per window, action enabled, camera FPS 8. Candidate start spacing is
   optional and does not control event delivery. Reject overlap. Which windows
   the CV sends is decided inside the CV.
3. Accept window metadata, an MP4 clip or JPEG per window, timestamped semantic samples, and all 174
   action scores with exact profile/model/preprocessing/label compatibility.
   Validate package ownership, timestamps, byte limits and media types.
4. Deliver through the real agent: preserve atomic persistence, sequence order,
   retries, hashes, fencing, and idempotency. Expire edge outbox records from
   durable acceptance time; keep control-plane retention on event time.
5. Store at most one full-frame clip per camera window when a clip is supplied.
   Set routine video retention to
   4 GB/site or 2 days, whichever first; separate image and incident budgets.
   Protect clips held by incidents on any related observation. Retain search
   metadata and mark expired media explicitly.
6. Group search by camera window at the strongest matching timestamp, retaining
   related zone context. Scores rank only. Add playback to existing cards/details
   with thumbnail, duration/play badge, explicit Video Unavailable, and highest
   scoring action metadata when available.
7. Build V9 CV and agent images, implement V9 control-plane support, and migrate
   selected stopped deployments using backups and sequence-preserving outbox
   import. Then switch `config/current-cv-contract.json`. Do not relabel the
   supplied V8 image as V9 or rewrite historical records in place.
8. Gate enablement on real-agent integration, retry/idempotency, shared-clip
   retention, browser playback, and measured bandwidth/storage at target camera
   load. No aggregate FPS cap: every camera runs at its requested fps.

The supplied image defaults to 4-second windows, four semantic samples per window,
action enabled, and CV environment configuration. It has no separate `scene_windows`
binding and still advertises 8.0/7.0/1.0. It is the implementation starting point,
not a qualified V9 artifact. Model/profile identities stay pinned.
