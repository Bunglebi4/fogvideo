"""Профилирование операций по кадрам для трёх сцен -> data/profile_<scene>.json"""
import json, sys, os
import numpy as np, cv2
from proc import MotionDetector, HogDetector, YoloxDetector, timed, jpeg_size, iou

D = os.path.join(os.path.dirname(__file__), "..", "data")
STEP = 5  # анализируется каждый 5-й кадр (2 кадр/с)


def load_frames():
    cap = cv2.VideoCapture(os.path.join(D, "vtest.avi"))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr


def make_scene(frames, active, idle, seed=0):
    """Сцена той же длины: активные окна берутся из записи, в паузах - статичный фон + шум."""
    if idle == 0:
        return frames, np.ones(len(frames), bool)
    bg = np.median(np.stack(frames[::10]), axis=0).astype(np.uint8)
    rng = np.random.default_rng(seed)
    out, act, src = [], [], 0
    while len(out) < len(frames):
        for _ in range(active):
            out.append(frames[src % len(frames)]); act.append(True); src += 1
        for _ in range(idle):
            n = rng.normal(0, 2, bg.shape)
            out.append(np.clip(bg + n, 0, 255).astype(np.uint8)); act.append(False)
    return out[:len(frames)], np.array(act[:len(frames)])


SCENES = {"S1": (1, 0), "S2": (40, 60), "S3": (20, 180)}


def main():
    frames = load_frames()
    hog = HogDetector()
    nano = YoloxDetector(os.path.join(D, "yolox_nano.onnx"), 416)
    ys = YoloxDetector(os.path.join(D, "yolox_s.onnx"), 640, conf=0.5)
    for name, (a, i) in SCENES.items():
        sc, act = make_scene(frames, a, i)
        md_full, md_half = MotionDetector(1.0), MotionDetector(0.5)
        rec = []
        for k in range(0, len(sc), STEP):
            f = sc[k]
            (roi, _), t_md = timed(md_full, f)
            (roi_h, _), t_mdh = timed(md_half, f)
            r = {"k": k, "active": bool(act[k]), "t_md": t_md, "t_md_half": t_mdh,
                 "full_bytes": jpeg_size(f), "motion": roi is not None, "motion_half": roi_h is not None}
            if roi is not None:
                x0, y0, x1, y1 = roi
                crop = f[y0:y1, x0:x1]
                r["roi"] = roi
                r["roi_half"] = roi_h
                r["roi_frac"] = (x1 - x0) * (y1 - y0) / (f.shape[0] * f.shape[1])
                r["roi_bytes"] = jpeg_size(crop)
                dh, r["t_hog_roi"] = timed(hog, crop)
                dn, r["t_nano_roi"] = timed(nano, crop)
                off = lambda d: [(b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, b[4]) for b in d]
                r["det_hog_roi"] = off(dh); r["det_nano_roi"] = off(dn)
            if name == "S1":
                r["det_ref"], r["t_s_full"] = timed(ys, f)
                r["det_nano_full"], r["t_nano_full"] = timed(nano, f)
                r["det_hog_full"], r["t_hog_full"] = timed(hog, f)
            rec.append(r)
        json.dump(rec, open(os.path.join(D, f"profile_{name}.json"), "w"))
        m = np.mean([r["motion"] for r in rec])
        print(name, len(rec), "motion share", round(m, 3), flush=True)


if __name__ == "__main__":
    main()
