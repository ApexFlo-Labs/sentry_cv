"""V9-hos model parity on the GPU (plan Task 4 step 5). No model runs on the CPU.

Pose: person crops from site videos -> our letterbox vs Ultralytics LetterBox (pixels must match), one GPU inference,
then our decode_pose/to_frame vs Ultralytics non_max_suppression + scale_boxes/scale_coords on the SAME raw output.
Staff: our staff_input + staff_tensor on GPU vs the sample StaffClassifier(device="GPU").predict on the same crops.
Also: both models compile on the NPU (the default model-server device).
    python3 model_check.py [video ...]  (default: ~/Downloads/final_result/*.mp4)"""
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hos_models as hm  # noqa: E402

MODELS = Path(os.environ.get("HOS_MODELS", Path.home() / "Documents/v9-hos-2026-12-22/models"))
STAFF_DIR = Path.home() / "Downloads/Staff-Classifier/WAISL-Staff-Classifier"
N = 5


def person_crops(videos, core, pose):
    """Full frames through the pose model on the GPU (letterbox 512, our decode) -> person crops >= 120 px tall."""
    crops = []
    for video in videos:
        cap = cv2.VideoCapture(video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        for pos in np.linspace(0, total - 1, 12).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, frame = cap.read()
            if not ok:
                continue
            lb, scale, px, py = hm.letterbox(frame)
            out = pose(hm.pose_tensor(lb))[0]
            for xyxy, score, kp in hm.decode_pose(out, conf=0.5):
                box, _ = hm.to_frame(xyxy, kp, (0, 0), scale, px, py)
                if box[3] - box[1] >= 120:
                    x1, y1, x2, y2 = hm.pad_box(box, frame.shape[1], frame.shape[0])
                    crops.append((f"{Path(video).name}@{pos} {x1},{y1},{x2},{y2}", frame[y1:y2, x1:x2].copy()))
                    break
            if len(crops) >= N:
                return crops
        cap.release()
    return crops


def main():
    import openvino as ov
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops, nms as unms
    videos = sys.argv[1:] or sorted(glob.glob(str(Path.home() / "Downloads/final_result/*.mp4")))
    core = ov.Core()
    print("devices", core.available_devices)
    pose = core.compile_model(str(MODELS / "yolo11n-pose.xml"), "GPU")
    staff = core.compile_model(str(MODELS / "staffclassifier.xml"), "GPU")
    print("compiled on", pose.get_property("EXECUTION_DEVICES"), staff.get_property("EXECUTION_DEVICES"))
    crops = person_crops(videos, core, pose)
    assert len(crops) == N, f"only {len(crops)} person crops found"
    nms = getattr(unms, "non_max_suppression", None) or ops.non_max_suppression
    pose_ok = 0
    for name, crop in crops:
        ours_lb, scale, px, py = hm.letterbox(crop)
        ref_lb = LetterBox((512, 512), auto=False, center=True)(image=crop)[:, :, ::-1]
        same_pixels = ours_lb.shape == ref_lb.shape and int(np.abs(ours_lb.astype(int) - ref_lb.astype(int)).max()) == 0
        raw = pose(hm.pose_tensor(ours_lb))[0]
        ours = []
        for xyxy, score, kp in hm.decode_pose(raw):
            b, k = hm.to_frame(xyxy, kp, (0, 0), scale, px, py)
            ours.append((b, score, k))
        det = nms(torch.from_numpy(np.asarray(raw)), conf_thres=0.35, iou_thres=0.7, nc=1)[0]
        ref = []
        for row in det.numpy():
            b = ops.scale_boxes((512, 512), torch.tensor(row[None, :4]), crop.shape).numpy()[0]
            k = ops.scale_coords((512, 512), torch.tensor(row[6:].reshape(17, 3)), crop.shape).numpy()
            ref.append((b, float(row[4]), k))
        good = same_pixels and len(ours) == len(ref)
        worst_box = worst_kp = 0.0
        for (b, s, k), (rb, rs, rk) in zip(sorted(ours, key=lambda x: -x[1]), sorted(ref, key=lambda x: -x[1])):
            worst_box = max(worst_box, float(np.abs(b - rb).max()))
            vis = rk[:, 2] > 0.5
            worst_kp = max(worst_kp, float(np.abs(k[vis, :2] - rk[vis, :2]).max()) if vis.any() else 0.0)
            good = good and abs(s - rs) < 1e-4
        good = good and worst_box <= 2 and worst_kp <= 3
        pose_ok += good
        print(f"POSE {name}: letterbox same={same_pixels} people ours={len(ours)} ref={len(ref)} "
              f"box diff {worst_box:.2f}px keypoint diff {worst_kp:.2f}px -> {'OK' if good else 'FAIL'}")
    sys.path.insert(0, str(STAFF_DIR))
    from predict_openvino import StaffClassifier
    sample = StaffClassifier(MODELS / "staffclassifier.xml", device="GPU")
    staff_ok = 0
    for name, crop in crops:
        ours = hm.staff_prob(staff(hm.staff_tensor(hm.staff_input(crop)))[0])
        ref = sample.predict(crop)["staff_probability"]
        good = abs(ours - ref) < 1e-3
        staff_ok += good
        print(f"STAFF {name}: ours {ours:.5f} sample {ref:.5f} -> {'OK' if good else 'FAIL'}")
    for xml in ("yolo11n-pose.xml", "staffclassifier.xml"):
        compiled = core.compile_model(str(MODELS / xml), "NPU")
        print(f"NPU compile {xml}: {compiled.get_property('EXECUTION_DEVICES')}")
    print(f"POSE PARITY {'OK' if pose_ok == N else 'FAIL'} {pose_ok}/{N}")
    print(f"STAFF PARITY {'OK' if staff_ok == N else 'FAIL'} {staff_ok}/{N}")
    return 0 if pose_ok == N and staff_ok == N else 1


if __name__ == "__main__":
    sys.exit(main())
