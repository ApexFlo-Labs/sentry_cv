"""Wire identifiers for the shared BGR, five-landmark AdaFace model."""

PROFILE = "adaface-ir101-int8-v1"
MODEL_ID = "adaface-ir101"
MODEL_VERSION = "int8-v1"
WEIGHT_REVISION = "adaface_ir101_int8-v1"
PREPROCESSING = "adaface-112-bgr-5landmark-chw-f32-minus1to1-v1"
LEGACY_PROFILE = "adaface-ir101-v18.1"
FACE_PROFILES = frozenset((PROFILE, LEGACY_PROFILE))
