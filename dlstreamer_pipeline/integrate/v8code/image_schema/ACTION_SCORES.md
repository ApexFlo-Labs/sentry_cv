# Action scores in scene windows (`scene_sample.action`) — for management

DRAFT extension 2026-12-02 (sceneWindows). Read with `sentry-v8-contract.yaml` (`actionProfiles`, `sceneWindows`).

## What arrives

Every analysed scene window event (`scene_sample`, `trigger: "window"`) can carry:

```json
"action": {
  "profile_id": "videomae-small-ssv2-v1",
  "scores": [0.0012, 0.0004, ...],          // exactly 174 numbers
  "frames_started_at": "...", "frames_ended_at": "...", "frame_count": 16,
  "model_id": "...", "model_version": "...", "preprocessing_id": "..."
}
```

- `scores[i]` is the score of label `i` in `action-profiles/videomae-small-ssv2-v1.labels.json`
  (key `"i"` → label text). The order never changes for this `profile_id`; a different model or label set gets a new
  `profile_id`.
- The scores are softmax probabilities: each is between 0 and 1, and the 174 add up to 1. They describe the
  16 frames between `frames_started_at` and `frames_ended_at`, which are inside the window and inside its clip.
- With `scope: "geometry"` the scores describe only the zone's bounding box (`zone_id`). With `scope: "full_frame"`
  they describe the whole camera view.
- The edge sends all 174 scores and decides nothing. It applies no threshold, no top-k and no alarm.

## What the labels mean

The model is VideoMAE-small trained on Something-Something v2: 174 short **motion templates** such as
`Moving [something] down`, `Opening [something]`, `Pushing [something] from left to right`,
`Turning the camera left while filming [something]`. `[something]` is any object. The model names the motion it
sees, not the object or the place. A shutter is never named, but the shutter's movement can appear as
`Moving [something] up` or `Moving [something] down`.

## How to use them (measured 2026-12-02, activity test videos)

- **Search and ranking, not detection.** Scores are low in absolute terms; a clear motion reached 0.35, and most
  windows have no label above about 0.1. Compare a camera or zone against its own normal level instead of using a fixed
  threshold. Example: on a shutter zone, `Moving [something] up` averaged 0.093 while the shutter moved and 0.012
  otherwise (7.7×).
- **Use zones for a specific activity.** On the full frame of the same camera the same label stayed under 0.02.
- **Camera motion dominates handheld or moving views.** The `Turning the camera …` and
  `Approaching [something] with your camera` labels then win. On fixed CCTV cameras these labels mean the picture
  itself moved (shake, PTZ, tampering).
- **SigLIP2 vectors are the main search signal** (text or image query). Action scores refine or re-rank the result.
  Both come from the same window and point into the same clip (`window.clip_observation_id`).
