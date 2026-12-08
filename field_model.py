"""Two-stage field model from field_model.p: relevance gate, then human/animal detector. Needs only onnxruntime + numpy."""
import pickle
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def gate_score(g, X):
    X = l2n(np.atleast_2d(X))
    if g["method"] == "mahalanobis":
        d = X - g["mean"]
        return np.sqrt(np.einsum("ij,jk,ik->i", d, g["precision"], d))
    if g["method"] == "cosine_centroid":
        return 1 - (X @ g["centroids"].T).max(1)
    if g["method"] == "one_class_svm":
        return -g["svm"].decision_function(g["pca"].transform(X))


def session(onnx_bytes):
    so = ort.SessionOptions(); so.log_severity_level = 3
    return ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])


def nms(boxes, scores, iou):
    order, keep = scores.argsort()[::-1], []
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = rest[inter / (area(boxes[[i]]) + area(boxes[rest]) - inter + 1e-9) < iou]
    return np.array(keep, int)


def predict(img, bundle, gate_sess, det_sess):
    img = ImageOps.exif_transpose(img).convert("RGB")
    g, d = bundle["gate"], bundle["detector"]
    x = np.asarray(img.resize((g["input_size"],) * 2, Image.BILINEAR), np.float32) / 255.0
    x = ((x - g["norm_mean"]) / g["norm_std"]).transpose(2, 0, 1)[None].astype(np.float32)
    score = float(gate_score(g, gate_sess.run(None, {"images": x})[0])[0])
    if score > g["threshold"]:
        return "off_topic", score, {}, []
    s = d["imgsz"]; w, h = img.size; r = min(s / w, s / h); nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (s, s), (114, 114, 114)); px, py = (s - nw) // 2, (s - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    x = (np.asarray(canvas, np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = det_sess.run(None, {det_sess.get_inputs()[0].name: x})[0][0].T
    cls, conf = out[:, 4:].argmax(1), out[:, 4:].max(1); k = conf >= d["conf"]
    xywh, cls, conf = out[k, :4], cls[k], conf[k]
    xyxy = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2]
    keep = nms(xyxy + cls[:, None] * 4096, conf, d["iou"]) if len(conf) else np.array([], int)
    counts = {n: int((cls[keep] == c).sum()) for c, n in bundle["class_names"].items()}
    boxes = [(bundle["class_names"][int(cls[i])], float(conf[i]), ((xyxy[i] - [px, py, px, py]) / r).tolist()) for i in keep]
    return ("detected" if len(keep) else "empty_field"), score, counts, boxes


def load(path):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle, session(bundle["gate"]["backbone_onnx"]), session(bundle["detector"]["onnx"])
