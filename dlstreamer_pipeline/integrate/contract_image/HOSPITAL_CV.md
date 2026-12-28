# V9-hos: hospital CV rules (CV-side, not part of the contract)

The contract (`runtime/image_schema_v9_hos/`) says what goes in and out. This page says how the CV decides.
Code: `fall_rules.py` (fall states), `staff_vote.py` (staff vote), `hos_models.py` (pre/post-processing, device
check), `hos_worker.py` (per-camera model requests), `hospital.py` (glue on the V8 rules thread). Defaults are the
dataclass defaults in those files; desired state does not change them.

## Models (plain OpenVINO files, pinned in `hospital_models.sha256`)

| Use | File | Input | Device |
|---|---|---|---|
| Pose (fall) | `yolo11n-pose` (stock Ultralytics export) | 512×512 letterbox, RGB, pad 114 | GPU or NPU (`FALL_POSE_DEVICE`, default = model server's device) |
| Staff | `staffclassifier` (WAISL MobileNetV3-L) | 224×224 person crop | GPU or NPU (`STAFF_DEVICE`) |

- CPU is refused for both (`check_devices`): no model inference on the CPU.
- Pose decode: score 0.35, greedy NMS IoU 0.7, keypoints kept at confidence ≥ 0.30. GPU parity with Ultralytics
  pre/post-processing: box ≤ 0.24 px, keypoints ≤ 0.48 px (`tests/hospital/model_check.py`).
- Both run on the existing model server through the camera's own `#hos` request line. When a model is busy the
  request is skipped at once and counted (`pose_skipped`, `staff_skipped`); nothing waits.

## Who is watched

- Only people (`pedestrian` detections with a V8 track) whose foot point is inside a `fall_detection` area (or the
  whole frame for `full_frame`). Staff crops only inside a `staff_classification` area.
- A camera with neither binding does no hospital work at all. A live config change bumps a generation: pending
  results of the old config are dropped, open fall episodes of a removed binding close silently.

## Fall decision (`FallTracker`)

- Pose every 0.5 s per watched person, every frame while a fall candidate, every 2 s after 10 s without change.
  If a crop gives no torso (the detector boxed only part of the body, e.g. the legs of a lying person), the next
  crops of that person are wide (pad 2.0) for 10 s and the skeleton covering >= 70 % of the box is used.
- "Down" = torso ≤ 45° from horizontal, or box wider than tall (w/h ≥ 1.0) when the torso is not visible; an
  undetermined pose counts as neither up nor down. "Upright" needs positive evidence: not fallen and torso ≥ 75°
  (a not-fallen pose with a lying torso is neither).
- `fall_detected` after **3 s** down (`stay_down_s`), when the pose itself shows down (or the box is on the ground)
  or the person was upright in the last 8 s; time only adds up between observations at most 1 s apart (a missed
  second never counts as "down").
- Fast descent (down within 1 s of upright) → `severity: critical`; slower → `warning`.
- **Beds** (`bed_geometry_ids`): context, not silencing.
  - lower body (hips/ankles) below the bed → `beside_bed`;
  - fast fall inside the bed polygon → `in_bed_area`; slow lie-down inside a bed → no event (going to bed);
  - was in a bed in the last 12 s and now down outside it → `bed_fall`, `from_bed`, always `critical`.
- Not a fall (intentional): a slow, controlled descent (more than 1 s) without lying flat (torso ≥ 45°), or a person
  voted `staff` going down slowly without lying flat (kneeling, bed-side care). This guard ends once the person
  has not moved for 3 s: still and down is reported either way.
- `fall_recovered` after 2 s upright, only for an episode whose `fall_detected` was accepted by delivery (the
  delivery side holds the recovery until that detection is acknowledged, and drops it if the detection failed); then a
  60 s cooldown for that person.
- Lost track: the box is searched (pad 0.5) every 0.5 s for 10 s; a lying pose found there counts as down time
  (searches 0.5 s apart add up); an upright pose found there only breaks the count, never recovers. A new track is
  re-attached to an open episode when it is itself down (w/h ≥ 0.85; a standing person never takes over an
  episode) and IoU ≥ 0.5 with the last box (unique) or its centre is within one box height, within 120 s; the 2 s
  upright count starts from zero after re-attach. After 120 s unseen the episode closes without an event.
- One fall, one alarm: a track confirming a fall where another open fall already is (IoU >= 0.3 or centre within one
  box height) raises nothing; if that other track is lost, it takes over its episode (fall-04 clip: legs track).
- Tracking loss or occlusion is never a recovery.
- While anyone is watched, the camera's motion gate is held awake (header slot 110) so no frame is skipped.

## Staff vote (`StaffVote`)

- Crops from people at least 80 px tall: the first 5 one second apart, then a re-check every 60 s.
- Decision after 3 crops: mean staff probability ≥ 0.5 → `staff`, else `non_staff`; `role_confidence` is the mean
  (or 1 − mean). Before that: `role: unknown`. A decided role flips only after 3 contrary crops in a row.

## Evidence

- `fall_detected` / `fall_recovered`: the full source frame of that observation (GPU JPEG). If the engine no longer
  holds it, the frame copied when the person became a candidate; else `evidence_status: unavailable`.

## Removed

- Fire/smoke: no model in the image, no inference; the fire branch is a pass-through that never gets frames.

## Engine stall restart (2026-12-23)
An i915 GPU hang resets the shared person detector's GPU context; the engine never recovers in-process, so every camera
stops. The worker stops itself and the supervisor restarts it. The limit is now 20 s of no output once the engine has
produced output (60 s before that, for a slow first GPU inference). The stall check itself is unchanged (frames in,
main + motion-gate-quiet frames under 5 % of the cameras' fps). Code: `contract_glue.stall_seconds`,
`fast_stall_restart_patch.py`.

## Fewer GPU frame reads (2026-12-23)
Each crop reads (CPU-maps) a GPU frame the shared detector may still be using, the suspected trigger of the i915 hang.
- The worker takes every queued job for the same frame together, reads the area covering all their boxes once, and
  cuts each crop from it (`HosWorker._take_frame_crops`).
- A pose check within 0.25 s of due (at most half its interval) joins a frame that is read anyway, so people's checks
  share frames (`Hospital._flush_poses`). Nobody is checked earlier than that, so a still person (every 2 s) is checked
  at most about 12 % more often and a moving person (every 0.5 s) at most twice as often while out of step; they fall
  into step after one check.

## Bed-fall clip fixes (2026-12-28, user OK "yes go")
Clip: a woman rolls on a hospital bed, then slides off and ends crouched on the floor beside it, half behind the bed.
r9 raised nothing: the shared V9 detector found a person in 1 of ~90 frames (bed + person boxed as car/bus), and her
final posture (torso 66 deg, box w/h 0.96) missed the ground rule (w/h >= 1.0).
- Pose sweep (`Hospital._sweep`): on a camera with a fall binding and nobody tracked inside a fall area, pose runs on
  the full frame at most every 0.5 s (only on frames the motion gate lets through); the best-scoring person found
  inside a fall area is followed by FallTracker with crops around their box (pad 0.5), with its own presence id (uuid)
  and track id `pose-<8 hex>` (no person event carries them: the detector never saw this person). A swept person who
  is down keeps being searched there even when others are tracked; not finding them is never a recovery; idle and not
  found for 10 s: forgotten. When the detector later tracks the same fallen person, reattach moves the episode to the
  track (one alarm). Cost: at most 2 full-frame pose requests/s per such camera.
- Left the bed, now low (`FallTracker`, `off_bed_low`): only with a bed zone configured: someone whose lower body was
  in a bed within recent_bed_s (12 s), now outside every bed, torso < 75 deg and box w/h >= 0.85 counts as down
  (bed_fall / from_bed, critical, after 3 s). A visitor kneeling (never in the bed), sitting on the edge (w/h < 0.85)
  and someone up for longer than 12 s stay quiet.
Not covered: a patient missed by the detector while someone else is tracked in the same fall area is not swept.
