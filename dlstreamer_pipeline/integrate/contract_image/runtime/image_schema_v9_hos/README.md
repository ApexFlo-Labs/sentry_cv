# Sentry V9-hos (hospital) target contract

**V9-hos** is the hospital variant of V9 (`contract: sentry-v9-hos`). Everything below is V9 unless the
"V9 → V9-hos" section says otherwise. Message `schema_version` stays **9.0**.

## V9 → V9-hos

- **Removed:** the `fire_smoke` app, the `fire_smoke_suspected` and `fire_smoke_cleared` outputs, and their
  `hazard` / `hazard_episode_id` fields.
- **Added apps:**
  - `fall_detection`: `scope` `full_frame` or `geometry`, `geometry_ids`, optional `bed_geometry_ids` (zones of
    the same camera that are beds; they give context to a fall, they do not hide it), `object_types: ["person"]`.
  - `staff_classification`: `scope`, `geometry_ids`, `object_types: ["person"]`.
- **Added outputs:**
  - `fall_detected`: `fall_episode_id`, `presence_id`, `track_id`, `zone_id`, `fall_type` (`fall`, `bed_fall`),
    `severity` (`warning`, `critical`), `bed_context` (`no_bed`, `beside_bed`, `in_bed_area`, `from_bed`),
    `down_started_at`, `bbox_normalized`, `evidence_status` (`attached` with one full source frame in
    `evidence_ids`, or `unavailable` with none).
  - `fall_recovered`: `fall_episode_id`, `presence_id`, `track_id`, `down_seconds`, `evidence_status`; sent only
    after a `fall_detected` of the same episode was delivered.
- **Added field:** optional `role` (`staff`, `non_staff`, `unknown`) and `role_confidence` (0-1, only with `staff`
  or `non_staff`) on observations of a person inside a `staff_classification` area.
- **Unchanged:** every other app, output, field, delivery rule and version.


Status: development runtime implemented; release qualification pending.

The [face enrollment 1.0 extension](FACE_ENROLLMENT.md) specifies guided capture,
two-way WebSocket communication, the confirmed AdaFace INT8 profile and the
six-to-nine approved-crop rule. This source pack implements the enrollment schemas and reference validator.
Runtime capability and release qualification are tracked separately in the release manifest.

Every boundary is version **9.0**, including unchanged payloads: desired state,
observations, evidence, embeddings, acknowledgements, multi-box delivery, and
local delivery-agent handoff. Ingest routes are `/api/v9/ingest/*`; local
agent routes are `/v9/packages` and `/v9/status`. Delivery modes are `local_v9`
and `remote_v9`. Model/profile IDs retain their actual model revisions.

`scene_windows` is a separate, explicitly selected deployment/camera binding.
It does not replace or implicitly enable `scene_search`. Both can coexist.
Windows analyse the configured full frame or zones. When a zone window carries
or references a clip, that clip contains the original full camera view.

The control plane resolves and records these defaults once per deployment
revision, then sends the effective configuration to CV:

| Setting | Default |
| --- | --- |
| Analysis window duration | 4 seconds; maximum 4 |
| Candidate window spacing | Optional. Omit for consecutive windows; if supplied, must be at least the duration |
| Semantic samples per window | 4 (evenly spread over the window) |
| Action analysis | enabled when the window binding is selected |
| Camera FPS | 8 |
| Routine video retention | 4,000,000,000 bytes per site or 2 days, whichever first |

Stored routine video is subject to this rolling retention budget. Image budgets and incident-held media
remain separate. There is no aggregate FPS cap: every camera is processed at the fps Desired State asks for.

The optional analysis window length defaults to 4 seconds. Omit
`start_interval_seconds` for consecutive candidate windows. Which windows are
sent, and whether a window carries a clip, is decided inside the CV and is not
part of this contract. A sent window carries semantic vectors, optional action
scores, and either one full-frame MP4 covering the window or one JPEG from
inside it. Scores rank search results.
Search returns one result per camera window at its strongest matching timestamp.
Keep existing cards/details and media area, adding a thumbnail, duration/play
badge, and player. Show **Video Unavailable** for missing or unplayable media and
the highest-scoring action when scores exist. Skipped analysis has no action
result and never means no activity.

The 4-second cap applies to the analysis window. A physical clip can be longer
because it begins at a preceding keyframe; it must cover the complete window.
Keep the 20 MiB evidence limit and explicit failure/fallback states. Browser
playback defaults to H.264 in MP4; unsupported source codecs require a playback
rendition or an unavailable state.

Source reviewed: [ApexFlo-Labs/sentry_cv at commit 553daab](https://github.com/ApexFlo-Labs/sentry_cv/tree/553daabc960a43d5d8ae3cf2d3b364e3b063efa9/dlstreamer_pipeline/integrate/contract_image/runtime/image_schema).
Source image: `ghcr.io/apexflo-labs/sentinel-cv-dls-integrate:v1-2026-12-03-553daab`,
digest `sha256:5f4caccb1cc623b3cbdec76a296ef6b20ab8172d909d8ccacd627db62ff5914e`.
That image declares contract 8.0, wire/multi-box 7.0, and handoff 1.0. It uses
environment-driven windows and is **not a V9 release**. `release.yaml` records it
as source material, with no qualified V9 image.

The migration list and contract describe the V9 rollout and wire boundary.
[Migration list](MIGRATION.md) · [V9-hos contract](sentry-v9-hos-contract.yaml)
Historical packs remain available to validate and migrate existing data.

From this directory, run `python3 validate_contract.py` to validate the upstream
V9 examples and the enrollment regressions. `face-enrollment.example.json`
is a durable manifest. `enrollment-live.example.json` contains its candidate JPEGs
as base64 and an example status snapshot. The validator uses both files to verify
the manifest and its raw evidence hashes.

The enrollment capability is `face_enrollment: "1.0"`. The schemas and durable
handoff use V9 identifiers. The reference validator checks a final package
against the desired-state revision that authorized the session. A caller still
needs authoritative session state to verify approvals, lease ownership across
deployments, and that Finish was accepted.
