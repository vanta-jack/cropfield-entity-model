# How to load `field_model.p` and predict

```bash
pip install -r requirements.txt
python scripts/verify_pickle.py models/field_model.p samples/*.jpg
```

Each image gets one of three statuses:

- `off_topic`: the photo isn't a low-altitude drone view.
- `empty_field`: it's a drone view with no humans or animals.
- `detected`: humans and/or animals were found, with a count for each class.

From your own code:

```python
from PIL import Image
from field_model import load, predict

bundle, gate_sess, det_sess = load("models/field_model.p")   # pickle.load + two ONNX Runtime sessions
status, gate_distance, counts, boxes = predict(Image.open("photo.jpg"), bundle, gate_sess, det_sess)
```

`boxes` is a list of `(label, confidence, [x1, y1, x2, y2])` in the original image's pixels. PyTorch isn't needed.
