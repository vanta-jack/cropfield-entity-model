# How to load `field_model.p` and predict

```bash
pip install numpy pillow scikit-learn onnxruntime
python scripts/verify_pickle.py outputs/field_model.p photo1.jpg photo2.jpg
```

Each image gets one of three statuses:

- `off_topic`: the photo isn't a low-altitude drone view.
- `empty_field`: it's a drone view with no humans or animals.
- `detected`: humans and/or animals were found, with a count for each class.

To use the model from your own code, `pickle.load` the file and copy `predict()` from `scripts/verify_pickle.py`. PyTorch isn't needed.
