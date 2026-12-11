# V9 scene-window action scores

An analysed `scene_sample` with `trigger: window` from a `scene_windows` binding
may carry `action`. Scores describe the full frame of that window. Scene-search
samples remain independent. Action analysis defaults to enabled for selected
window bindings and can be disabled in deployment configuration.

Pinned profile: `videomae-small-ssv2-v1`; model
`MCG-NJU/videomae-small-finetuned-ssv2`; revision
`openvino-fp16-9070d80b1e56`; preprocessing
`scene-window-16f-224h-centercrop224-imagenet-v1`.

`scores[i]` corresponds to key `i` in
`action-profiles/videomae-small-ssv2-v1.labels.json`. Send all 174 softmax scores,
each in [0,1], with sum 1 within tolerance 0.000001. The label file SHA-256 is
`a64ff220bc4bd12c7429c6131ba7907d30da6603617885d175f8d3f0dc655390`.
Any label, weight, or preprocessing change requires a new profile ID.

Scores are motion-template ranking signals, not calibrated business-action
decisions. SigLIP2 remains the semantic search signal. Do not use action-score
thresholds for rules or alerts; boolean business-action detection requires its
own definition and validation. Metadata may display the highest-score label,
breaking ties by the lowest label index.

The model consumes 16 evenly selected frames. Repeat available frames when a
2-second window has fewer than 16 samples. `frames_started_at` and
`frames_ended_at` are actual first and last source-frame timestamps within the
window and its clip. Qualify this sampling policy on target hardware.

Action scores are not L2-normalized embeddings; keep them on the observation.
Skipped windows omit scores. Missing scores never imply no activity.
