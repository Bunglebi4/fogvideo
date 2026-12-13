"""FogVideo: модули обработки кадра (детекция движения, ROI, распознавание)."""
import time
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class MotionDetector:
    """MOG2 + морфология; scale<1 - детекция на уменьшенном кадре."""

    def __init__(self, scale=1.0, history=200, var_threshold=25, min_area=0.002):
        self.scale = scale
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold,
                                                     detectShadows=False)
        self.min_area = min_area

    def __call__(self, frame):
        h, w = frame.shape[:2]
        small = frame if self.scale == 1.0 else cv2.resize(
            frame, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA)
        mask = self.bg.apply(small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sh, sw = small.shape[:2]
        boxes = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > self.min_area * sh * sw]
        if not boxes:
            return None, mask
        x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
        k = 1.0 / self.scale
        x0 = max(0, int(x0 * k) - 16); y0 = max(0, int(y0 * k) - 32)
        x1 = min(w, int(x1 * k) + 16); y1 = min(h, int(y1 * k) + 32)
        return (x0, y0, x1, y1), mask


class HogDetector:
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, img):
        if img.shape[0] < 128 or img.shape[1] < 64:
            return []
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), scale=1.1)
        return [(int(x), int(y), int(x + w), int(y + h), float(s))
                for (x, y, w, h), s in zip(rects, np.ravel(weights))]


class YoloxDetector:
    """YOLOX (ONNX, onnxruntime, 1 поток). Возвращает людей (класс COCO 0)."""

    def __init__(self, path, size, conf=0.4, nms=0.45):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.size = size
        self.conf, self.nms = conf, nms
        grids, strides = [], []
        for s in (8, 16, 32):
            g = size // s
            yv, xv = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((g * g, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def __call__(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        nh, nw = int(h * r), int(w * r)
        pad[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.sess.run(None, {"images": blob})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        score = out[:, 4] * out[:, 5]  # класс person
        keep = score > self.conf
        if not keep.any():
            return []
        xy, wh, score = xy[keep], wh[keep], score[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), self.conf, self.nms)
        res = []
        for i in np.ravel(idx):
            x, y, bw, bh = boxes[i]
            res.append((int(x), int(y), int(x + bw), int(y + bh), float(score[i])))
        return res


def timed(fn, *a):
    t = time.perf_counter()
    r = fn(*a)
    return r, (time.perf_counter() - t) * 1000.0


def jpeg_size(img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return len(buf)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
