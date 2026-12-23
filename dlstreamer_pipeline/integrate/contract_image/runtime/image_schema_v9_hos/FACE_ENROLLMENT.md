# V9 face enrollment contract extension — 1.0

Date: 2026-12-11. The V9 source pack implements the wire schemas and reference validation.
Runtime qualification and joint release sign-off are pending.

This document defines the enrollment extension to Sentry V9. The confirmed
CV model and crop-count rules below supersede the earlier enrollment draft.
Existing V9 analytics and durable-delivery guarantees remain unchanged.
New routes, capabilities and schema branches described here must be implemented
and qualified by both teams before enrollment is enabled.

## 1. Operator flow and ownership

**Select camera → enter/select person → follow guidance → approve photos → Save.**

Management owns names, person records, camera coordination, session lifecycle,
storage and recognition matching. CV owns capture, face alignment, guidance,
candidate quality and face embedding extraction. The delivery agent owns the
authenticated live relay and final durable delivery. CV never receives a name
or the named-person gallery. Person locking is not required: the operator is
responsible for approving photos of the intended person.

Management resolves the selected physical camera across deployment aliases,
acquires an exclusive enrollment lease, snapshots which analytics were running,
and pauses normal analytics for that camera in every deployment. Other cameras
continue running. Enrollment starts only after those pauses are acknowledged.
Exactly one CV owner captures that camera in enrollment-only mode; pausing
analytics must not stop this owner's enrollment stream. For version 1, allow
one active enrollment per physical camera and per owning deployment.

Management starts the session through the owning camera's desired-state block:

```json
{
  "enrollment": {
    "session_id": "11111111-1111-4111-8111-111111111111",
    "expires_at": "2026-12-11T10:10:00Z"
  }
}
```

Camera identity and stream access come from that camera's existing configuration.
Names and browser camera credentials are not part of this block. The default
capture timeout is 10 minutes and is configurable. All wire timestamps use UTC
with a trailing `Z`; the UI may display local time.

## 2. Confirmed face profile

The following wire identifiers are assigned by this extension. CV must echo
them consistently for enrollment and normal recognition using these weights.

| Field | Value |
| --- | --- |
| `profile_id` | `adaface-ir101-int8-v1` |
| `kind` | `face` |
| `model_id` | `adaface-ir101` |
| `model_version` | `int8-v1` |
| Runtime | OpenVINO; AdaFace IR101 INT8 |
| `weight_revision` | `adaface_ir101_int8-v1` |
| `preprocessing_id` | `adaface-112-bgr-5landmark-chw-f32-minus1to1-v1` |
| Input | Five-landmark alignment to 112 × 112; BGR; float32; channel-first; pixels scaled to [-1, 1] |
| Output | 512 finite numeric values; L2-normalized to unit length |
| `normalization` | `l2` |

CV uses the same baked weights, alignment template and preprocessing in both
paths. Its release manifest must identify the exact model artifacts and alignment
implementation; a change affecting compatibility requires a new profile or
revision. Do not silently relabel older `adaface-ir101-v18.1` vectors as this
profile. Management compares only matching profiles/revisions/preprocessing.

## 3. Pose slots and approval rules

| Slot | Maximum approved crops |
| --- | ---: |
| `front` | 3 |
| `left_30` | 1 |
| `right_30` | 1 |
| `left_60` | 1 |
| `right_60` | 1 |
| `up` | 1 |
| `down` | 1 |

**Finish requires at least six approved crops, including at least one front
crop. Maximum: nine.** Other slots are optional; there is no additional
mandatory left/right requirement and no requirement to fill all seven slots.

Each candidate has a session-unique UUID, pose, captured timestamp, stable source-frame
UUID, JPEG and quality/angle metadata. Yaw is in degrees from the camera view. Approved crops must be distinct:
reapproving the same candidate never increments the count, and repeated copies
of the same source frame or identical JPEG must not fill additional positions.
CV may apply stricter near-duplicate quality filtering and report its reason.

Approving a full slot fails explicitly; CV never silently replaces an approved
crop. Before Finish, rejecting an approved candidate revokes it and frees its
slot. Both CV and Management validate counts and slot limits. CV preserves the
exact approved crop bytes and their association with the extracted face.

## 4. Two-way live transport

```text
Browser ⇄ Management ⇄ delivery agent ⇄ CV camera stream
```

The delivery agent initiates an authenticated outbound **WSS** connection to
Management at `/api/v9/enrollment/live`. Use its existing deployment-bound
machine identity and camera allowlist; credentials remain in the agent.
Management associates sessions with that authenticated deployment, never with
an untrusted deployment ID supplied in a message.

CV connects to the agent's **`/v9/enrollment/live` WebSocket over the existing
Unix-domain socket**. Socket ownership/permissions follow the V9 handoff
boundary. The browser connects to a same-origin authenticated Management
WebSocket at `/api/v1/identity/enrollment/sessions/{session_id}/live`.
Management enforces operator access and session/site ownership. No inbound
camera-box port or direct browser-to-camera connection is required.

These are new extension endpoints. The CV-to-agent socket handshake, route and
relay must be implemented together by the CV and delivery-agent teams.

### Messages

Every message includes `type` and `session_id`. JSON JPEG fields use base64.
Preview/status sequences increase within a session; receivers discard older
sequences. Pose names use the slot identifiers above.

| Direction | `type` | Required payload besides type/session |
| --- | --- | --- |
| CV → Management | `enrollment_preview` | `camera_id`, `seq`, `captured_at`, `jpeg` |
| CV → Management | `enrollment_status` | `camera_id`, `seq`, `state`, `guidance`, nullable normalized `face_box`, `slots` |
| CV → Management | `enrollment_candidate` | `candidate_id`, `slot`, `captured_at`, `source_frame_id`, `crop_jpeg`, `yaw`, `pitch`, `roll`, `quality` |
| CV → Management | `enrollment_command_result` | `command_id`, `ok`, `reason` |
| Management → CV | `approve` / `reject` | `command_id`, `candidate_id` |
| Management → CV | `finish` / `cancel` | `command_id` |

Quality contains `score`, `mirror_cos`, `detector_confidence`, `sharpness` and
`ada_norm`; these are diagnostics, not recognition acceptance thresholds.
Guidance supports `no_face`, `multiple_faces`, `too_far`, `too_close`, `blurry`,
`tilted`, `not_a_clear_face`, `relocked`, `turn_more`, `turn_less`, `hold_still`
and `ok`; unused guidance values are harmless. Multiple faces need not trigger
person locking, but the offered candidate must identify the face being approved.

Status contains **arrays of candidates per slot**, not a single candidate field:
each slot reports its capacity and candidates with `candidate_id` and state
`offered` or `approved`. Empty slots have an empty candidate array. This replaces
the upstream draft's single-candidate slot representation so front can hold three.

Commands are session-scoped. While a session exists, repeat command IDs with
identical content return the recorded outcome without applying it twice;
reusing an ID with different content is an explicit conflict. Reasons include
`unknown_candidate`, `slot_full`, `insufficient_approved_crops`,
`front_required`, `session_ended` and `command_conflict` as applicable.
Management changes approval state only after CV acknowledges the command.

### Reconnect, bounds and privacy

Live delivery is best effort. Previews and candidates are memory-only: do not
write them to the durable outbox, database, media store or logs. Keep queues
bounded, replace old previews with newer previews, and prioritize commands,
results and status over previews. Negotiate/enforce message-size and preview-rate
limits; defaults are at most 2 previews/second, 1 MiB decoded per JPEG and 2 MiB
per live JSON message. Reject oversized messages explicitly.

On reconnect, CV sends an authoritative status snapshot and resends current
offered/approved candidate JPEGs from memory. Management reconciles counts from
that snapshot and may repeat an unacknowledged command with its original ID.
It must not replay every missed preview. If CV restarted or lost temporary
capture data, fail the session; retry uses a new session ID.

## 5. Finish and final durable package

UI **Save** sends `finish`. CV first verifies counts, acknowledges acceptance,
freezes the approved set and generates one embedding per approved crop. Only
the aligned face derived from that approved crop may produce its embedding.
No change to the approved set is allowed after accepted Finish. A command
acknowledgement or live `done` status alone is not database-save confirmation.

CV submits one complete V9 package through the existing `/v9/packages` handoff:

- `protocol_version: "9.0"`; stable package ID and deployment ID.
- Observation: `schema_version: "9.0"`, `event_type: "face_enrollment"`, stable
  observation ID, deployment/camera/config revision, observed/start/end times,
  `enrollment: {session_id, slots, crop_count}`, evidence IDs and embedding IDs.
  `slots` lists the unique filled slots; `crop_count` counts all approved crops.
  Normal analytics `use_case_id` and `stream_session_id` are null; parent
  `presence_id` and `source_frame_id` are absent.
- Evidence: one approved JPEG per crop with stable evidence ID, parent observation
  ID, captured time, its own source-frame ID, pose slot, angles, quality, dimensions,
  content type, byte size and SHA-256. Include `candidate_id` for approval linkage.
  The saved JPEG is the operator-approved crop; the model's aligned 112 × 112 input
  is derived from it with the declared preprocessing.
- Embeddings: one per evidence item, with stable embedding ID, observation/evidence
  IDs, `enrollment_session_id`, captured time, that crop's source-frame ID, profile
  fields from section 2, scalar quality and the 512-value vector. No presence ID
  or use-case ID. Never require the parent observation to have the crop's frame ID.

For this event, schema and relational validation must explicitly support missing
analytics associations without weakening normal recognition validation. Verify
camera/session ownership, counts, slot limits, unique IDs, hashes, complete
one-to-one crop/embedding linkage and compatible profiles. Reject nonfinite,
wrong-dimension or non-unit vectors (unit-norm tolerance: 0.001).

The agent durably accepts and retries the final package using unchanged V9
ordering/acknowledgement guarantees and `/api/v9/ingest/*`. Reuse all IDs on
retry: identical retries are duplicates; conflicting content is rejected.
Only approved crops become persistent. After durable agent acceptance, CV may
release its temporary crop memory. Delivery retries do not need the camera.

## 6. Management storage and recognition

| Storage | Content |
| --- | --- |
| Person / identity | Name and person/cluster ID in the appropriate site/identity scope |
| New enrollment sessions | Session/person/camera/deployment IDs, operator, expiry, lifecycle, paused-processing snapshot and final observation ID |
| Existing events | Final enrollment observation and its associations |
| Existing evidence + media storage | Approved JPEG files; relational metadata, pose, quality, candidate and session provenance |
| Existing face embeddings | One vector per approved crop, its full model profile and evidence/session associations |
| Existing identity samples / named references | Explicit links from approved embedding IDs to the enrolled person |

Store the name once on the person record, not on every vector. Do not duplicate
vectors into session JSON or automatically add unapproved recognition samples to
the enrolled references. Persist partial uploads as incomplete; atomically mark
enrollment complete and activate its reference set only when all promised
evidence and embeddings have been validated and stored. Retry partial ingestion
without creating duplicate samples. Explicitly approved additions to an existing
person preserve existing references unless the operator requests replacement.

Normal recognition sends the same face profile. Management compares its
L2-normalized vector with the stored examples using **cosine similarity**
(dot product for unit vectors). The acceptance threshold and multi-example
aggregation must be qualified with real enrollment/recognition samples. There
is no arbitrary default threshold in this contract; automatic named matching
for this new profile stays disabled until a tested matching policy is configured.

## 7. Lifecycle and recovery

CV capture states: `starting`, `capturing`, `finishing`, `done`, `cancelled`,
`expired`, `failed`. Management also distinguishes `saving` from `completed`.
During enrollment, camera health `enrolling` / reason `enrollment_session` is
expected; it is not a camera outage. Readiness still lists that camera.

- **Cancel before accepted Finish:** discard temporary crops, end the session
  and remove enrollment mode. A late package cannot activate a cancelled session.
- **Capture expiry:** same cleanup as Cancel. Expiry does not abandon a package
  after Finish has already been accepted.
- **Browser disconnect:** retain the session until expiry; allow reconnect;
  never auto-approve a candidate.
- **Camera/CV failure before durable finalization:** report the reason, fail the
  session and discard temporary data. A new capture uses a new session ID.
- **After accepted Finish:** Cancel is disabled. If embedding generation fails
  before handoff, fail explicitly. If delivery or database saving fails after
  durable handoff, show saving/retry status and retry idempotently.
- **Normal processing:** Management restores only analytics that were running
  before enrollment, once CV has exited enrollment mode. Restore after completion,
  cancellation, expiry or capture failure; delivery retries may continue separately.
- **Management restart or lost live connection:** reconcile the persisted lease,
  deadline, desired state and agent/CV state. Ended IDs must never restart capture.
  An edge-enforced deadline exits abandoned capture without relying on a browser;
  Management's reconciler restores other paused deployments when reachable.

Do not report success merely because the live socket closed. Cleanup must be
idempotent, and stale cleanup must not release another session's camera lease.

## 8. Implementation and acceptance checklist

Both teams implement `face_enrollment: "1.0"` capability negotiation, the V9
desired-state/health/event/evidence/embedding schema extensions, the profile
above, the new live routes and the multi-candidate slot status shape. Publish an
updated contract fingerprint with matching CV, agent and Management releases.
The UI must not offer capture on an image without the capability. Keep the
existing V9 ingestion and local package protocol; do not substitute V7/V8 schemas.

Qualification must demonstrate:

1. Pausing/restoring the physical camera across deployments without stopping
   other cameras, including previously stopped deployments and concurrent starts.
2. Counts 5/6/9, mandatory front, front capacity 3, other capacities 1, duplicate
   approvals/crops, rejection and exact approved-photo-to-vector correspondence.
3. Reconnect, duplicate/conflicting commands, expiry, CV/Management restarts,
   bounded live queues and no persisted preview/unapproved crop data.
4. Complete, partial, duplicate and conflicting durable deliveries; cancellation
   races; no premature success or partial identity-reference activation.
5. Same-profile enrollment-to-recognition cosine comparisons using real samples
   and a documented, tested matching policy before enabling automatic recognition.

**CV-team sign-off:** confirm enrollment-only camera mode, these wire/profile
identifiers, the WebSocket/Unix-socket relay boundary and crop/embedding behavior.
Model details and the six-to-nine crop rule are confirmed; new transport routes,
payload additions and recovery behavior above are the concrete integration
contract proposed for joint sign-off and implementation.
