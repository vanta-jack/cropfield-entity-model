"""Write web/model.json for the GitHub Pages frontend.

The page downloads models/field_model.p itself and slices the ONNX models and gate arrays out of it,
so this file only records where each payload sits inside the pickle plus the metadata the page needs.
Rerun it whenever field_model.p changes.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "models" / "field_model.p"


def samples():
    """Prepared examples, in the same order and with the same labels as the notebook's section 8b gallery."""
    gallery = ROOT / "samples" / "gallery.json"
    if gallery.exists():
        items = json.loads(gallery.read_text())
    else:
        items = [{"file": p.name, "label": p.stem.replace("_", " ")} for p in sorted((ROOT / "samples").glob("*.jpg"))]
    missing = [i["file"] for i in items if not (ROOT / "samples" / i["file"]).exists()]
    if missing:
        sys.exit(f"samples missing: {missing}")
    return items


def main():
    raw = P.read_bytes()
    b = pickle.loads(raw)
    g, d = b["gate"], b["detector"]
    if g["method"] != "mahalanobis":
        sys.exit(f"the web page only implements the mahalanobis gate, bundle has {g['method']!r}")

    def locate(payload):
        if not isinstance(payload, bytes):
            payload = np.ascontiguousarray(payload, "<f4").tobytes()
        at = raw.find(payload)
        if at < 0 or raw.find(payload, at + 1) >= 0:
            sys.exit("payload not found exactly once in field_model.p")
        return {"offset": at, "length": len(payload)}

    meta = {
        "p_file": "models/field_model.p",
        "p_size": len(raw),
        "parts": {
            "gate_onnx": locate(g["backbone_onnx"]),
            "detector_onnx": locate(d["onnx"]),
            "gate_mean": locate(g["mean"]),
            "gate_precision": locate(g["precision"]),
        },
        "gate": {k: g[k] for k in ("method", "threshold", "input_size", "backbone")}
        | {"norm_mean": g["norm_mean"].tolist(), "norm_std": g["norm_std"].tolist()},
        "detector": {k: d[k] for k in ("name", "imgsz", "conf", "iou")},
        "class_names": {str(k): v for k, v in b["class_names"].items()},
        "benchmarks": b["benchmarks"],
        "created": b["created"],
        "samples": samples(),
    }
    out = ROOT / "web" / "model.json"
    out.write_text(json.dumps(meta, indent=1, default=float))
    print(f"wrote {out.relative_to(ROOT)} for {P.name} ({len(raw) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
