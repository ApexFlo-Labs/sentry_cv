VideoMAE-small fine-tuned on Something-Something v2 - OpenVINO FP16 IR
Source: MCG-NJU/videomae-small-finetuned-ssv2 (Hugging Face), converted with OpenVINO 2026.0.0-20965-c6d6a13a886-releases/2026/0 (ov.convert_model, compress_to_fp16=True). 21.9M params.
Use: action/direction label for a rolling buffer (4 s, 16 frames) - pair with SigLIP2 scene embedding.

INPUT  pixel_values  float32 [1,16,3,224,224]  (batch, frames, channels RGB, H, W)
  16 frames evenly spaced over the buffer (e.g. 4 s window -> one frame every 0.25 s), oldest first.
  Per frame: RGB, resize shortest side to 224 (bilinear), center crop 224x224, scale /255,
  normalize mean [0.485,0.456,0.406] std [0.229,0.224,0.225]  (see preprocessor_config.json)
OUTPUT logits float32 [1,174] -> softmax -> labels.json (index -> SSv2 label, e.g. "Moving [something] down")

Validated (D:\TRAINING\activity_data\test_set\openvino_precision_test): identical direction/search results to PyTorch FP32
(top-1 same 99.6% over 225 windows). INT8 version was NOT selected (top-1 changed in ~24% of windows).
Self-check: run check_input_shutter_closing.npy -> compare top-5 with check_expected.json.
Speed measured only on Ryzen 9950X CPU (~98 ms/window incl. nothing else); edge-box speed not yet measured.
