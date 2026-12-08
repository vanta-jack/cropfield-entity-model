# Reference: `field_model.p` contents

`pickle.load` returns a `dict`:

| Key | Contents |
|---|---|
| `format` | `"field_entity_model/1"` |
| `class_names` | `{0: "human", 1: "animal"}`; animal = sheep + cattle |
| `detector` | `name` (`yolo11s`/`yolo11m`), `onnx` (raw ONNX bytes), `imgsz`, `conf`, `iou` |
| `gate` | `method`, its parameters (`mean`+`precision`, `centroids`, or `pca`+`svm`), `threshold`, `backbone_onnx` (MobileNetV3-Large feature extractor), `input_size`, `norm_mean`, `norm_std` |
| `statuses` | `["off_topic", "empty_field", "detected"]` |
| `benchmarks` | gate and detector benchmark tables on the shared test split |
| `versions` | library versions of the training run |
| `run_mode`, `created` | run metadata |

**Detector ONNX:** input `images` with shape `1×3×imgsz×imgsz` (RGB, 0–1, letterboxed with grey 114); output `1×6×N` (`cx, cy, w, h, score_human, score_animal`).

**Gate ONNX:** input `images` with shape `B×3×224×224` (direct resize, ImageNet-normalised); output `embedding` with shape `B×960`.
