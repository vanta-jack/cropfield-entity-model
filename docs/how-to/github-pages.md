# How to publish the GitHub Pages version

`index.html` with `web/` is a static copy of the Streamlit app. It needs no server: the browser downloads `models/field_model.p`, cuts the two ONNX models and the Mahalanobis gate arrays out of it, and runs the same gate → detector pipeline as `field_model.predict()` with [onnxruntime-web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). Photos never leave the browser.

## Publish

Pages builds from `main`, folder `/` (Settings → Pages). Push to `main`, and the site appears at `https://<owner>.github.io/<repo>/`. `.nojekyll` makes Pages serve the files as they are.

## After retraining

The page finds each payload inside the pickle through byte offsets in `web/model.json`. Whenever `models/field_model.p` changes, regenerate them and commit both files:

```bash
python scripts/export_web.py
```

If the offsets are stale, the page says so instead of running the wrong bytes.

## Test locally

```bash
python -m http.server 8000
```

Open http://localhost:8000/?sample=sheep_cattle_1. Opening `index.html` as a file doesn't work, because browsers block `fetch` from `file://`.

## Limits

- The first visit downloads the 53.5 MB pickle, after which the browser caches it.
- Only the Mahalanobis gate is ported. `export_web.py` refuses a bundle that uses another gate.
- Inference is single-threaded WebAssembly, so the detector is slower than in Python.
