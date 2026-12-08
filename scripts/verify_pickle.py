"""Reload field_model.p with pickle and run the two-stage model on images, using only onnxruntime + numpy.

usage: python scripts/verify_pickle.py path/to/field_model.p image [image ...]
"""
import sys, time
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field_model import load, predict

if __name__ == "__main__":
    t0 = time.time()
    bundle, gate_sess, det_sess = load(sys.argv[1])
    print(f"loaded {sys.argv[1]} in {time.time() - t0:.1f}s: gate={bundle['gate']['method']}  detector={bundle['detector']['name']}  "
          f"classes={bundle['class_names']}  created={bundle['created']}")
    for p in sys.argv[2:]:
        t = time.time(); status, score, counts, _ = predict(Image.open(p), bundle, gate_sess, det_sess)
        print(f"{p.split('/')[-1][:44]:44s} {status:12s} {str(counts):28s} gate={score:.3f} ({(time.time() - t) * 1000:.0f} ms)")
