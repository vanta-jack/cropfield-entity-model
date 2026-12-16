"""Builds notebooks/field_entity_model.ipynb from the cell list below."""
import re
from pathlib import Path
import nbformat as nbf

CELLS = []
def add(cell):
    # Stable cell ids; section headings get "section-<n>" so links can jump there (Colab: #scrollTo=section-8b).
    m = re.match(r"#{2,3} (\d+[a-z]?)\.", cell.source)
    cell.id = f"section-{m.group(1)}" if m else f"cell-{len(CELLS)}"
    cell.metadata["id"] = cell.id
    CELLS.append(cell)
def md(s): add(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): add(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Field Entity Model: humans and unwanted animals from a drone's view

> **Warning: GPU runtime required.** The complete pipeline can run in Google Colab with a T4 GPU (in Colab: *Runtime → Change runtime type → T4 GPU*), or faster on Kaggle using its free dual-T4 accelerator. A full run takes an estimated 7–15 hours on a T4-class GPU, and much longer on a CPU.
>
> **Tip: test the model without waiting for a full run.** The trained model is directly loadable and testable at [vanta-jack.github.io/cropfield-entity-model](https://vanta-jack.github.io/cropfield-entity-model/). It has the same prepared example gallery as section 8b and accepts your own drone photos by drag-and-drop. It runs in the browser, so nothing is uploaded.
>
> **Keep the session running.** Some steps take a long time, especially dataset download (section 1), detector training (section 5) and fine-tuning (section 9). Keep the tab open and the runtime connected until the last cell finishes; if the runtime disconnects, its progress is lost and the notebook has to be run again from the top.

**CPEEL4 end-term machine learning model.** Given a low-altitude drone photo of a field, the model:

1. **Gate:** decides whether the photo is a low-altitude drone view at all; anything else (selfies, street photos, close-ups) is rejected as *off-topic*.
2. **Detector:** draws boxes around **humans** (`0`) and **unwanted animals** (`1` = sheep and cattle), counts them, and reports **empty field** when there are none.

The notebook follows the ML development steps: load data → explore → prepare features and labels → train/test split → train → evaluate → predict on new input → save and reload the model (`field_model.p`).

Every method (three gate variants, two detectors) is benchmarked for correctness on **the same held-out test split**.

**Proof of concept.** The target pests on crop fields are smaller animals such as chickens and goats, but the public drone datasets available for this project have no labelled chickens or goats (WAID's ten species are sheep, cattle, seal, camel, kiang, zebra, crocodile, elephant, deer and horse). Sheep and cattle are therefore used as stand-ins for the `animal` class. This notebook is a proof of concept: the same pipeline can be retrained on chickens, goats or other target animals once labelled drone images of them are available.

Section 9 is an optional extension after the required steps: fine-tuning the chosen detector on hard examples, with recommended next steps for further gains.
""")

md("## 0. Installing and importing libraries")
code(r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxruntime", "onnxslim", "kagglehub", "ipywidgets"], check=False)
""")
code(r"""
import os, re, io, json, glob, time, random, shutil, pickle, platform
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

import torch, torchvision
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.covariance import LedoitWolf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import onnx, onnxruntime as ort
import ultralytics
from ultralytics import YOLO
import ipywidgets as widgets
from IPython.display import display, clear_output
try:
    from google.colab import output as colab_output
    colab_output.enable_custom_widget_manager()
except ImportError:
    pass

RUN_MODE = os.environ.get("FEM_RUN_MODE", "full")   # "smoke" = tiny run that only checks the pipeline
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path.cwd()
OUT = WORK / "outputs"; OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = Path("/tmp/fem") ; SCRATCH.mkdir(parents=True, exist_ok=True)

N_GPU = torch.cuda.device_count()
DEVICE = ",".join(str(i) for i in range(N_GPU)) if N_GPU else "cpu"

CFG = dict(
    full=dict(imgsz=640, epochs=60, patience=15, hours_per_model=4.0, batch={"yolo11s": 32, "yolo11m": 16},
              per_source_cap=None, offtopic_per_source=400, workers=4),
    smoke=dict(imgsz=320, epochs=1, patience=1, hours_per_model=0.2, batch={"yolo11s": 8, "yolo11m": 8},
               per_source_cap=80, offtopic_per_source=40, workers=2),
)[RUN_MODE]
DETECTORS = ["yolo11s", "yolo11m"]
CLASS_NAMES = {0: "human", 1: "animal"}
PICKLE_LIMIT_MB = 95   # GitHub rejects files over 100 MB in a standard push; the 5 MB margin keeps field_model.p committable without Git LFS

print(f"mode={RUN_MODE}  gpus={N_GPU} ({[torch.cuda.get_device_name(i) for i in range(N_GPU)]})  device={DEVICE}")
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
            "scikit-learn": sklearn.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}
VERSIONS
""")

md(r"""
## 1. Dataset acquisition

| Role | Kaggle dataset | Used for |
|---|---|---|
| Humans + empty fields | [nikolasgegenava/sard-search-and-rescue](https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue) | class `0: human`; its empty tiles are the *empty field* negatives |
| Animals | [sugamg/wildlife-aerial-imagery-dataset](https://www.kaggle.com/datasets/sugamg/wildlife-aerial-imagery-dataset) (WAID) | sheep + cattle → class `1: animal` |
| Faint humans + empty wilderness (section 9 only) | [ademarco02/heridal-human](https://www.kaggle.com/datasets/ademarco02/heridal-human) (HERIDAL) | class `0: human`; very small people and empty forest/rock tiles |
| Off-topic (test only) | [tapakah68/selfies-id-images-dataset](https://www.kaggle.com/datasets/tapakah68/selfies-id-images-dataset) | selfies |
| Off-topic (test only) | [xthink/coco-2017-val-images](https://www.kaggle.com/datasets/xthink/coco-2017-val-images) | everyday photos |
| Off-topic (test only) | [ziya07/uav-based-agricultural-image-dataset](https://www.kaggle.com/datasets/ziya07/uav-based-agricultural-image-dataset) | plant/soil close-ups |

On Kaggle the datasets are attached as notebook inputs. Elsewhere (e.g. Colab) they are fetched with `kagglehub`.
""")
code(r"""
DATASETS = {
    "sard":   ("nikolasgegenava/sard-search-and-rescue", "search-and-rescue"),
    "waid":   ("sugamg/wildlife-aerial-imagery-dataset", "WAID-final - Copy"),
    "heridal": ("ademarco02/heridal-human", "heridal-human"),
    "agri":   ("ziya07/uav-based-agricultural-image-dataset", "UAVs Images"),
    "selfie": ("tapakah68/selfies-id-images-dataset", "Selfies ID Images dataset"),
    "coco":   ("xthink/coco-2017-val-images", "val2017"),
}
SEARCH_ROOTS = [Path("/kaggle/input"), WORK / "data" / "raw", WORK.parent / "data" / "raw"]

def find_dir(base, name, max_depth=5):
    for depth in range(max_depth + 1):
        hits = sorted(glob.glob(os.path.join(glob.escape(str(base)), *(["*"] * depth), glob.escape(name))))
        hits = [h for h in hits if os.path.isdir(h)]
        if hits:
            return Path(hits[0])
    return None

def locate(key):
    slug, marker = DATASETS[key]
    for root in SEARCH_ROOTS:
        if root.exists() and (hit := find_dir(root, marker)):
            return hit
    import kagglehub
    base = Path(kagglehub.dataset_download(slug))
    return find_dir(base, marker) or base

ROOT = {k: locate(k) for k in DATASETS}
for k, v in ROOT.items():
    print(f"{k:8s} {v}")
assert all(ROOT.values()), "a dataset is missing"
""")

md("## 2. Exploring the data")
code(r"""
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def read_yolo(txt):
    if not os.path.exists(txt):
        return np.zeros((0, 5), np.float32)
    rows = [l.split() for l in open(txt) if l.strip()]
    return np.array(rows, np.float32).reshape(-1, 5)

POOL = ThreadPoolExecutor(32)   # Kaggle inputs are network-mounted, so file reads are done in parallel

def image_size(p):
    with Image.open(p) as im:
        return im.size

def scan_yolo(images_dir, labels_dir, source):
    paths = [p for p in sorted(Path(images_dir).iterdir()) if p.suffix.lower() in IMG_EXT]
    sizes = POOL.map(image_size, paths)
    boxes = POOL.map(lambda p: read_yolo(Path(labels_dir) / f"{p.stem}.txt"), paths)
    return [dict(source=source, path=str(p), stem=p.stem, w=w, h=h, boxes=b) for p, (w, h), b in zip(paths, sizes, boxes)]

sard = [r for s in ("train", "valid", "test") for r in scan_yolo(ROOT["sard"] / s / "images", ROOT["sard"] / s / "labels", "sard")]
waid = [r for s in ("train", "test") for r in scan_yolo(ROOT["waid"] / "images" / s, ROOT["waid"] / "labels" / s, "waid")]
WAID_NAMES = ["sheep", "cattle", "seal", "camelus", "kiang", "zebra", "crocodile", "elephant", "deer", "horse"]

def summarize(recs, names):
    cls = Counter(int(c) for r in recs for c in r["boxes"][:, 0])
    return {"images": len(recs), "empty images": sum(len(r["boxes"]) == 0 for r in recs),
            **{names[c]: n for c, n in sorted(cls.items())}}

pd.DataFrame({"SARD": summarize(sard, ["human"]), "WAID": summarize(waid, WAID_NAMES)}).fillna(0).astype(int)
""")
code(r"""
sizes = pd.DataFrame([(r["source"], f'{r["w"]}x{r["h"]}') for r in sard + waid], columns=["source", "size"])
sizes.groupby("source")["size"].value_counts().groupby(level=0).head(5).rename("images").to_frame()
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for recs, label, keep in ((sard, "SARD human", {0}), (waid, "WAID sheep+cattle", {0, 1})):
    b = np.concatenate([np.c_[r["boxes"], np.full(len(r["boxes"]), r["w"]), np.full(len(r["boxes"]), r["h"])] for r in recs if len(r["boxes"])])
    b = b[np.isin(b[:, 0], list(keep))]
    ax[0].hist(b[:, 3] * b[:, 5], bins=60, range=(0, 200), alpha=.6, label=label)
    ax[1].hist(b[:, 4] * b[:, 6], bins=60, range=(0, 200), alpha=.6, label=label)
    per_img = [int(np.isin(r["boxes"][:, 0], list(keep)).sum()) for r in recs]
    ax[2].hist([n for n in per_img if n], bins=40, range=(0, 80), alpha=.6, label=label)
for a, t in zip(ax, ("box width (px)", "box height (px)", "boxes per image (non-empty)")):
    a.set_title(t); a.legend()
plt.tight_layout(); plt.savefig(OUT / "eda_boxes.png", dpi=110); plt.show()
""")
code(r"""
def draw(path_or_img, boxes=(), color=(0, 255, 0), width=3, preds=None):
    im = ImageOps.exif_transpose(Image.open(path_or_img)).convert("RGB") if isinstance(path_or_img, (str, Path)) else path_or_img.copy()
    d = ImageDraw.Draw(im); W, H = im.size
    for c, x, y, w, h in boxes:
        d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=color, width=width)
    for p in preds or []:
        d.rectangle(p["xyxy"], outline=(255, 40, 40), width=width)
    return im

def grid(images, titles, cols=4, size=4, path=None):
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size))
    for a in np.atleast_1d(axes).ravel(): a.axis("off")
    for a, im, t in zip(np.atleast_1d(axes).ravel(), images, titles):
        a.imshow(im); a.set_title(t, fontsize=9)
    plt.tight_layout()
    if path: plt.savefig(path, dpi=100)
    plt.show()

rng = random.Random(SEED)
picks = (rng.sample([r for r in sard if len(r["boxes"])], 3) + rng.sample([r for r in sard if not len(r["boxes"])], 1)
         + rng.sample([r for r in waid if set(r["boxes"][:, 0]) == {0}], 2) + rng.sample([r for r in waid if set(r["boxes"][:, 0]) == {1}], 2))
grid([draw(r["path"], r["boxes"]) for r in picks],
     [f'{r["source"]}: {len(r["boxes"])} boxes' for r in picks], path=OUT / "eda_samples.png")
""")
code(r"""
def list_images(root, pattern="*"):
    return sorted(str(p) for p in Path(root).rglob(pattern) if p.suffix.lower() in IMG_EXT)

offtopic_pool = {"selfie": list_images(ROOT["selfie"], "Selfie_*"), "coco": list_images(ROOT["coco"]), "agri": list_images(ROOT["agri"])}
print({k: len(v) for k, v in offtopic_pool.items()})
grid([ImageOps.exif_transpose(Image.open(random.Random(i).choice(v))).convert("RGB") for i, v in enumerate(offtopic_pool.values()) for _ in range(1)],
     [f"off-topic: {k}" for k in offtopic_pool], cols=3, size=3.5)
""")

md(r"""
## 3. Preparing features and labels

**Detector labels.** SARD keeps `0: human`. From WAID only images of sheep (`0`) or cattle (`1`) are kept and both become `1: animal`; the other eight WAID species are dropped together with their images. SARD's empty tiles stay in with empty label files, so the detector learns what an *empty field* looks like.

**Groups (to prevent leakage).** SARD tiles cut from the same original photo share a prefix (`gss1008_jpg.rf.<hash>` → `gss1008`). WAID frames are numbered in flight order, so runs of 10 consecutive frames form one group. A whole group always lands in the same split.

**Gate features.** Every image is turned into a 960-number embedding by a frozen ImageNet MobileNetV3-Large (classifier head removed), run through ONNX Runtime from the exact ONNX bytes that are saved in `field_model.p`.
""")
code(r"""
def sard_group(stem):
    return "sard_" + re.sub(r"_(jpg|jpeg|png)\.rf\..*$", "", stem)

def waid_group(stem, cls):
    m = re.search(r"(\d+)$", stem)
    return f"waid_{cls}_{int(m.group(1)) // 10 if m else stem}"

records = []
for r in sard:
    records.append({**r, "boxes": r["boxes"], "group": sard_group(r["stem"]), "stratum": "sard"})
for r in waid:
    cls = set(r["boxes"][:, 0].astype(int))
    if cls and cls <= {0, 1}:
        b = r["boxes"].copy(); b[:, 0] = 1
        name = WAID_NAMES[min(cls)]
        records.append({**r, "boxes": b, "group": waid_group(r["stem"], name), "stratum": f"waid_{name}"})

if CFG["per_source_cap"]:
    rng = random.Random(SEED)
    records = [x for s in sorted({r["stratum"] for r in records})
               for x in rng.sample([r for r in records if r["stratum"] == s], min(CFG["per_source_cap"], sum(r["stratum"] == s for r in records)))]

df = pd.DataFrame([{"path": r["path"], "stratum": r["stratum"], "group": r["group"],
                    "humans": int((r["boxes"][:, 0] == 0).sum()), "animals": int((r["boxes"][:, 0] == 1).sum())} for r in records])
df["empty"] = (df.humans + df.animals) == 0
print(len(df), "images,", df.group.nunique(), "groups")
df.groupby("stratum").agg(images=("path", "size"), groups=("group", "nunique"), humans=("humans", "sum"), animals=("animals", "sum"), empty=("empty", "sum"))
""")
code(r"""
GATE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

class Embedder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        self.features, self.pool = m.features, m.avgpool
    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)

buf = io.BytesIO()
torch.onnx.export(Embedder().eval(), torch.zeros(1, 3, GATE_SIZE, GATE_SIZE), buf, input_names=["images"], output_names=["embedding"],
                  dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)
GATE_ONNX = buf.getvalue()
print(f"gate backbone ONNX: {len(GATE_ONNX) / 1e6:.1f} MB")

def gate_preprocess(img):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((GATE_SIZE, GATE_SIZE), Image.BILINEAR)
    x = (np.asarray(img, np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)

def make_session(onnx_bytes):
    so = ort.SessionOptions(); so.log_severity_level = 3
    return ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])

def embed(paths, sess, batch=64):
    out = []
    for i in range(0, len(paths), batch):
        x = np.stack(list(POOL.map(lambda p: gate_preprocess(Image.open(p)), paths[i:i + batch])))
        out.append(sess.run(None, {"images": x})[0])
    return np.concatenate(out).astype(np.float32)

gate_sess = make_session(GATE_ONNX)
t0 = time.time()
EMB = dict(zip(df.path, embed(df.path.tolist(), gate_sess)))
rng = random.Random(SEED)
OFFTOPIC = {k: rng.sample(v, min(CFG["offtopic_per_source"], len(v))) for k, v in offtopic_pool.items()}
OFF_EMB = {k: embed(v, gate_sess) for k, v in OFFTOPIC.items()}
print(f"embedded {len(EMB) + sum(map(len, OFFTOPIC.values()))} images in {time.time() - t0:.0f}s")
""")

md(r"""
## 4. Train/test split

Grouped split inside each stratum (SARD, WAID sheep, WAID cattle): **70 % train / 10 % validation / 20 % test**. The test split is fixed here and every method in sections 5–6 is scored on it.

Off-topic images are never used for fitting; they only appear in the gate's test.
""")
code(r"""
def grouped_split(d, test=0.2, val=0.1):
    split = pd.Series("train", index=d.index)
    for _, part in d.groupby("stratum"):
        g1 = GroupShuffleSplit(1, test_size=test, random_state=SEED)
        tr, te = next(g1.split(part, groups=part.group)); split[part.index[te]] = "test"
        rest = part.iloc[tr]
        g2 = GroupShuffleSplit(1, test_size=val / (1 - test), random_state=SEED)
        tr2, va = next(g2.split(rest, groups=rest.group)); split[rest.index[va]] = "val"
    return split

df["split"] = grouped_split(df)
assert df.groupby("group").split.nunique().max() == 1, "a group leaked across splits"
df.to_csv(OUT / "split.csv", index=False)
df.pivot_table(index="stratum", columns="split", values="path", aggfunc="size")[["train", "val", "test"]]
""")
code(r"""
# YOLO layout; animal images are repeated in train to offset the 10:1 human/animal imbalance
YOLO_DIR = SCRATCH / "yolo"; shutil.rmtree(YOLO_DIR, ignore_errors=True)
by_path = {r["path"]: r for r in records}
n_h = ((df.split == "train") & (df.humans > 0)).sum(); n_a = ((df.split == "train") & (df.animals > 0)).sum()
ANIMAL_REPEAT = int(np.clip(round(n_h / max(n_a, 1) / 2), 1, 4))
for row in df.itertuples():
    r = by_path[row.path]
    reps = ANIMAL_REPEAT if (row.split == "train" and row.animals) else 1
    for k in range(reps):
        name = f'{r["source"]}_{r["stem"]}' + (f"_rep{k}" if k else "")
        img = YOLO_DIR / "images" / row.split / (name + Path(row.path).suffix.lower())
        lbl = YOLO_DIR / "labels" / row.split / (name + ".txt")
        img.parent.mkdir(parents=True, exist_ok=True); lbl.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(row.path, img)
        lbl.write_text("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in r["boxes"]))
DATA_YAML = YOLO_DIR / "data.yaml"
DATA_YAML.write_text(f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: human\n  1: animal\n")
print("animal repeat:", ANIMAL_REPEAT, {s: len(list((YOLO_DIR / "images" / s).iterdir())) for s in ("train", "val", "test")})
""")

md(r"""
## 5. Training the model

### 5a. Relevance gate: three methods

All three are fit on the **train** in-domain embeddings only. Each gives an *off-topic score* (higher = less like a drone field view). The rejection threshold is the 95th percentile of the **validation** scores, so about 95 % of real field images should pass.

| Method | Score |
|---|---|
| Mahalanobis | distance to the training mean under a shrunk (Ledoit-Wolf) covariance |
| Cosine to centroid | `1 − cosine similarity` to the nearest of 8 k-means centroids |
| One-class SVM | negative SVM decision value on 64-d whitened PCA features |
""")
code(r"""
GATE_METHODS = ["mahalanobis", "cosine_centroid", "one_class_svm"]

def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

def fit_gate(method, X):
    X = l2n(X)
    if method == "mahalanobis":
        lw = LedoitWolf().fit(X)
        return {"method": method, "mean": lw.location_.astype(np.float32), "precision": lw.precision_.astype(np.float32)}
    if method == "cosine_centroid":
        km = KMeans(n_clusters=8, n_init=10, random_state=SEED).fit(X)
        return {"method": method, "centroids": l2n(km.cluster_centers_).astype(np.float32)}
    if method == "one_class_svm":
        pca = PCA(n_components=min(64, len(X) - 1), whiten=True, random_state=SEED).fit(X)
        return {"method": method, "pca": pca, "svm": OneClassSVM(nu=0.05, gamma="scale").fit(pca.transform(X))}

def gate_score(g, X):
    X = l2n(np.atleast_2d(X))
    if g["method"] == "mahalanobis":
        d = X - g["mean"]; return np.sqrt(np.einsum("ij,jk,ik->i", d, g["precision"], d))
    if g["method"] == "cosine_centroid":
        return 1 - (X @ g["centroids"].T).max(1)
    if g["method"] == "one_class_svm":
        return -g["svm"].decision_function(g["pca"].transform(X))

E = {s: np.stack([EMB[p] for p in df.path[df.split == s]]) for s in ("train", "val", "test")}
gates = {}
for m in GATE_METHODS:
    t0 = time.time(); g = fit_gate(m, E["train"])
    g["threshold"] = float(np.quantile(gate_score(g, E["val"]), 0.95))
    gates[m] = g; print(f"{m:16s} threshold={g['threshold']:.4f}")
""")

md(r"""
### 5b. Detector: YOLO11s vs YOLO11m

Both start from COCO-pretrained weights and are fine-tuned with identical settings at 640 px, the native tile size of SARD and close to WAID's. Vertical flips and rotation are added because a drone view has no fixed "up".

**Reusing trained weights.** To avoid retraining on every run, the resulting `best.pt` files and training logs are available in the dataset [`justinencabo/field-entity-model-weights`](https://www.kaggle.com/datasets/justinencabo/field-entity-model-weights). If that dataset is attached, the notebook loads those weights instead of retraining, and everything after this point (evaluation, choosing the winner, saving the pickle) still runs here. Set `FEM_REUSE_WEIGHTS=0`, or leave the dataset out, to train from scratch.
""")
code(r"""
RUNS = SCRATCH / "runs"
def train_detector(name):
    args = dict(data=str(DATA_YAML), imgsz=CFG["imgsz"], epochs=CFG["epochs"], patience=CFG["patience"], time=CFG["hours_per_model"],
                batch=CFG["batch"][name], device=DEVICE, workers=CFG["workers"], seed=SEED, project=str(RUNS), name=name, exist_ok=True,
                flipud=0.5, fliplr=0.5, degrees=10, mixup=0.1, close_mosaic=5, plots=True, verbose=False)
    cmd = ["yolo", "detect", "train", f"model={name}.pt"] + [f"{k}={v}" for k, v in args.items()]
    t0 = time.time()
    with open(OUT / f"train_{name}.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{name}: exit {rc}")
    assert rc == 0, open(OUT / f"train_{name}.log").read()[-3000:]
    return RUNS / name / "weights" / "best.pt", (time.time() - t0) / 60

def find_weights(name):
    for root in SEARCH_ROOTS:
        hits = sorted(root.glob(f"**/{name}_best.pt")) if root.exists() else []
        if hits:
            return hits[0]
    return None

def reuse_detector(name, weights):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    minutes = ckpt["train_results"]["time"][-1] / 60
    log = weights.parent / f"train_{name}.log"
    if log.exists():
        shutil.copy(log, OUT / f"train_{name}.log")
    print(f"{name}: reusing {weights} (trained {len(ckpt['train_results']['epoch'])} epochs)")
    local = RUNS / name / "weights" / "best.pt"   # inputs are read-only, and ONNX export writes next to the weights
    local.parent.mkdir(parents=True, exist_ok=True); shutil.copy(weights, local)
    return local, minutes

REUSE = os.environ.get("FEM_REUSE_WEIGHTS", "1" if RUN_MODE == "full" else "0") == "1"
TRAINED = {n: reuse_detector(n, w) if REUSE and (w := find_weights(n)) else train_detector(n) for n in DETECTORS}
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for n in DETECTORS:
    h = pd.DataFrame(torch.load(TRAINED[n][0], map_location="cpu", weights_only=False)["train_results"])
    ax[0].plot(h["epoch"], h["metrics/mAP50-95(B)"], label=n); ax[1].plot(h["epoch"], h["val/box_loss"], label=n)
ax[0].set_title("validation mAP50-95"); ax[1].set_title("validation box loss")
for a in ax: a.legend(); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=110); plt.show()
""")

md(r"""
## 6. Evaluating the model (same held-out test split for every method)

### 6a. Gate benchmark
- **In-domain pass rate:** share of test drone images the gate lets through (higher is better).
- **Off-topic rejection:** share of selfies / everyday photos / close-ups it rejects (higher is better).
- **Balanced accuracy** = mean of the two; **AUROC** measures the separation regardless of threshold.
""")
code(r"""
gate_rows = []
for m, g in gates.items():
    s_in = gate_score(g, E["test"]); passed = s_in <= g["threshold"]
    row = {"method": m, "in-domain pass": passed.mean()}
    s_off = {k: gate_score(g, v) for k, v in OFF_EMB.items()}
    for k, s in s_off.items(): row[f"reject {k}"] = (s > g["threshold"]).mean()
    all_off = np.concatenate(list(s_off.values()))
    row["off-topic reject"] = (all_off > g["threshold"]).mean()
    row["balanced acc"] = (row["in-domain pass"] + row["off-topic reject"]) / 2
    row["AUROC"] = roc_auc_score(np.r_[np.zeros(len(s_in)), np.ones(len(all_off))], np.r_[s_in, all_off])
    gate_rows.append(row)
gate_bench = pd.DataFrame(gate_rows).set_index("method").sort_values(["balanced acc", "AUROC"], ascending=False)
gate_bench.to_csv(OUT / "benchmark_gate.csv")
BEST_GATE = gate_bench.index[0]
print("winner:", BEST_GATE)
gate_bench.round(3)
""")
code(r"""
g = gates[BEST_GATE]
y_true = np.r_[np.zeros(len(E["test"]), int), np.ones(sum(map(len, OFF_EMB.values())), int)]
y_pred = (np.r_[gate_score(g, E["test"]), np.concatenate([gate_score(g, v) for v in OFF_EMB.values()])] > g["threshold"]).astype(int)
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=["drone field", "off-topic"]).plot(cmap="Blues")
plt.title(f"Gate confusion matrix ({BEST_GATE}, test)"); plt.savefig(OUT / "cm_gate.png", dpi=110); plt.show()
""")

md(r"""
### 6b. Detector benchmark
- **mAP50 / mAP50-95, precision, recall** from Ultralytics on the test split.
- **Count accuracy:** with the confidence threshold tuned on validation, how often the predicted number of humans *and* animals in an image is exactly right, the mean absolute count error, and how often an empty field is reported as empty.
""")
code(r"""
def gt_counts(split):
    d = df[df.split == split]
    return d.path.tolist(), d[["humans", "animals"]].to_numpy()

def predict_counts(model, paths, conf_floor=0.05):
    out = []
    for i in range(0, len(paths), 32):
        for res in model.predict(paths[i:i + 32], imgsz=CFG["imgsz"], conf=conf_floor, device=DEVICE.split(",")[0] if N_GPU else "cpu", verbose=False):
            out.append(np.c_[res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()])
    return out

def counts_at(preds, conf):
    return np.array([[((p[:, 0] == c) & (p[:, 1] >= conf)).sum() for c in (0, 1)] for p in preds])

CONF_GRID = np.round(np.arange(0.1, 0.71, 0.05), 2)
det_rows, DET = [], {}
for n in DETECTORS:
    model = YOLO(TRAINED[n][0])
    val_args = dict(data=str(DATA_YAML), split="test", imgsz=CFG["imgsz"], batch=16, device=DEVICE.split(",")[0] if N_GPU else "cpu",
                    project=str(RUNS), exist_ok=True, verbose=False)
    m = model.val(name=f"{n}_test", plots=True, **val_args)
    vp, vy = gt_counts("val"); tp, ty = gt_counts("test")
    vpred, tpred = predict_counts(model, vp), predict_counts(model, tp)
    conf = float(min(CONF_GRID, key=lambda c: np.abs(counts_at(vpred, c) - vy).sum()))
    tc = counts_at(tpred, conf); empty = ty.sum(1) == 0
    # mAP needs every box down to conf 0.001, but a confusion matrix at that level counts thousands of
    # near-zero-confidence boxes as false positives. Re-run at the tuned threshold the model actually uses.
    cm = model.val(name=f"{n}_test_cm", conf=conf, plots=True, **val_args).confusion_matrix.matrix
    DET[n] = dict(model=model, conf=conf, test_counts=tc, test_preds=tpred, cm=cm, val_dir=RUNS / f"{n}_test")
    det_rows.append({"model": n, "mAP50": m.box.map50, "mAP50-95": m.box.map, "precision": m.box.mp, "recall": m.box.mr,
                     **{f"mAP50 {CLASS_NAMES[c]}": m.box.ap50[i] for i, c in enumerate(m.box.ap_class_index)},
                     "count exact": (tc == ty).all(1).mean(), "count MAE human": np.abs(tc - ty)[:, 0].mean(),
                     "count MAE animal": np.abs(tc - ty)[:, 1].mean(), "empty-field acc": (tc[empty].sum(1) == 0).mean(),
                     "conf": conf})
det_bench = pd.DataFrame(det_rows).set_index("model")
det_bench
""")
code(r"""
def export_onnx(n):
    p = DET[n]["model"].export(format="onnx", imgsz=CFG["imgsz"], simplify=True, opset=17, dynamic=False, device="cpu", verbose=False)
    return Path(p).read_bytes()

for n in DETECTORS:
    DET[n]["onnx"] = export_onnx(n)
    sess = make_session(DET[n]["onnx"]); x = np.zeros((1, 3, CFG["imgsz"], CFG["imgsz"]), np.float32)
    for _ in range(3): sess.run(None, {sess.get_inputs()[0].name: x})
    t0 = time.time()
    for _ in range(10): sess.run(None, {sess.get_inputs()[0].name: x})
    det_bench.loc[n, "ONNX MB"] = len(DET[n]["onnx"]) / 1e6
    det_bench.loc[n, "CPU ms/img"] = (time.time() - t0) * 100

det_bench["fits pickle"] = det_bench["ONNX MB"] + len(GATE_ONNX) / 1e6 < PICKLE_LIMIT_MB
det_bench.to_csv(OUT / "benchmark_detector.csv")
MAP_TIE = 0.01
fits = det_bench[det_bench["fits pickle"]]
tied = fits[fits["mAP50-95"] >= fits["mAP50-95"].max() - MAP_TIE]
BEST_DET = tied.sort_values(["count exact", "CPU ms/img"], ascending=[False, True]).index[0]
print("tied on mAP50-95:", list(tied.index), "-> winner:", BEST_DET)
det_bench.round(3)
""")
md(r"""
#### Why YOLO11s is the better pick

On box accuracy the two models are tied: YOLO11m's mAP50-95 is only about 0.002 higher, far smaller than the gap you'd see from training the same model again with a different seed. So mAP can't separate them, and we look at what this model is actually for: **counting**.

- **YOLO11s counts better.** It gets the exact number of humans and animals right in about 87% of test images, against about 85% for YOLO11m.
- **YOLO11s is better at saying "empty field".** It reports empty test fields as empty about 99% of the time, against about 96% for YOLO11m. A false alarm on an empty field is the most annoying mistake for a user.
- **YOLO11s is smaller and faster.** It's about 2.7× faster on a CPU (about 130 ms against about 360 ms per image) and half the size (38 MB against 80 MB of ONNX). That leaves plenty of room under GitHub's 100 MB limit for `field_model.p`.

The rule in the cell above: any detector within 0.01 mAP50-95 of the best counts as tied, and among tied models the one with the best exact-count accuracy wins (the faster one if that is also tied). On this run's numbers, that rule picks YOLO11s.
""")
code(r"""
labels = ["human", "animal", "background"]
cm = DET[BEST_DET]["cm"]
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay(cm.astype(int), display_labels=labels).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_xlabel("True"); ax[0].set_ylabel("Predicted"); ax[0].set_title(f"Box-level confusion ({BEST_DET}, test)")

def scene(c): return np.select([(c[:, 0] > 0) & (c[:, 1] > 0), c[:, 0] > 0, c[:, 1] > 0], ["both", "humans", "animals"], "empty")
_, ty = gt_counts("test"); scenes = ["empty", "humans", "animals", "both"]
ConfusionMatrixDisplay(confusion_matrix(scene(ty), scene(DET[BEST_DET]["test_counts"]), labels=scenes), display_labels=scenes).plot(ax=ax[1], cmap="Greens", colorbar=False)
ax[1].set_title("Image-level scene confusion (test)")
plt.tight_layout(); plt.savefig(OUT / "cm_detector.png", dpi=110); plt.show()
""")

md("### 6c. Looking at the mistakes\nGreen = ground truth, red = prediction. Shown: the test images with the largest count error for the winning detector.")
code(r"""
tp, ty = gt_counts("test"); tc = DET[BEST_DET]["test_counts"]
err = np.abs(tc - ty).sum(1)
worst = np.argsort(-err)[:8]
ims, titles = [], []
for i in worst:
    res = DET[BEST_DET]["model"].predict(tp[i], imgsz=CFG["imgsz"], conf=DET[BEST_DET]["conf"], verbose=False)[0]
    ims.append(draw(tp[i], by_path[tp[i]]["boxes"], preds=[{"xyxy": b} for b in res.boxes.xyxy.cpu().numpy().tolist()]))
    titles.append(f"true h={ty[i,0]} a={ty[i,1]} | pred h={tc[i,0]} a={tc[i,1]}")
grid(ims, titles, path=OUT / "mistakes_detector.png")

g = gates[BEST_GATE]
wrong_in = [p for p in df.path[df.split == "test"] if gate_score(g, EMB[p])[0] > g["threshold"]][:4]
wrong_off = [p for k, ps in OFFTOPIC.items() for p, e in zip(ps, OFF_EMB[k]) if gate_score(g, e)[0] <= g["threshold"]][:4]
if wrong_in + wrong_off:
    grid([ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in wrong_in + wrong_off],
         ["field image rejected"] * len(wrong_in) + ["off-topic let through"] * len(wrong_off), path=OUT / "mistakes_gate.png")
""")

md(r"""
## 7. Identifying humans and animals in a new photo

The full pipeline below uses **only ONNX Runtime + NumPy** (no PyTorch), exactly what gets saved into `field_model.p`.
""")
code(r"""
def letterbox(img, size):
    w, h = img.size; r = min(size / w, size / h); nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), (114, 114, 114)); px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    return (np.asarray(canvas, np.float32) / 255.0).transpose(2, 0, 1)[None], r, px, py

def nms(boxes, scores, iou):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        order = order[1:][inter / (area(boxes[[i]]) + area(boxes[order[1:]]) - inter + 1e-9) < iou]
    return np.array(keep, int)

def load_sessions(bundle):
    return {"gate": make_session(bundle["gate"]["backbone_onnx"]), "det": make_session(bundle["detector"]["onnx"])}

def predict_field(img, bundle, sessions):
    img = ImageOps.exif_transpose(img).convert("RGB")
    g = bundle["gate"]
    score = float(gate_score(g, sessions["gate"].run(None, {"images": gate_preprocess(img)[None]})[0])[0])
    if score > g["threshold"]:
        return {"status": "off_topic", "gate_score": score, "counts": {}, "detections": []}
    d = bundle["detector"]; x, r, px, py = letterbox(img, d["imgsz"])
    out = sessions["det"].run(None, {sessions["det"].get_inputs()[0].name: x})[0][0].T
    cls, conf = out[:, 4:].argmax(1), out[:, 4:].max(1); k = conf >= d["conf"]
    xywh, cls, conf = out[k, :4], cls[k], conf[k]
    xyxy = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2]
    keep = nms(xyxy + cls[:, None] * 4096, conf, d["iou"]) if len(conf) else np.array([], int)
    xyxy = (xyxy[keep] - [px, py, px, py]) / r; xyxy = xyxy.clip(0, [img.width, img.height] * 2)
    dets = [{"label": bundle["class_names"][int(c)], "conf": float(s), "xyxy": b.tolist()} for b, c, s in zip(xyxy, cls[keep], conf[keep])]
    counts = {n: sum(x["label"] == n for x in dets) for n in bundle["class_names"].values()}
    return {"status": "detected" if dets else "empty_field", "gate_score": score, "counts": counts, "detections": dets}

def build_bundle():
    gate = {k: v for k, v in gates[BEST_GATE].items()}
    gate.update(backbone_onnx=GATE_ONNX, backbone="mobilenet_v3_large IMAGENET1K_V2 (features+avgpool)", input_size=GATE_SIZE,
                norm_mean=IMAGENET_MEAN, norm_std=IMAGENET_STD, resize="direct resize, no crop")
    return {"format": "field_entity_model/1", "class_names": dict(CLASS_NAMES),
            "detector": {"name": BEST_DET, "onnx": DET[BEST_DET]["onnx"], "imgsz": CFG["imgsz"], "conf": DET[BEST_DET]["conf"], "iou": 0.6},
            "gate": gate, "statuses": ["off_topic", "empty_field", "detected"],
            "benchmarks": {"gate": gate_bench.reset_index().to_dict("records"), "detector": det_bench.reset_index().to_dict("records")},
            "versions": VERSIONS, "run_mode": RUN_MODE, "created": time.strftime("%Y-%m-%d %H:%M:%S")}

bundle = build_bundle(); sessions = load_sessions(bundle)
test = df[df.split == "test"]
demo = [test[test.humans > 0].path.iloc[0], test[test.animals > 0].path.iloc[0], test[test["empty"]].path.iloc[0],
        OFFTOPIC["selfie"][0], OFFTOPIC["coco"][0]]
ims, titles = [], []
for p in demo:
    img = Image.open(p); res = predict_field(img, bundle, sessions)
    ims.append(draw(ImageOps.exif_transpose(img).convert("RGB"), preds=res["detections"]))
    titles.append(res["status"] + ("  " + ", ".join(f"{k}={v}" for k, v in res["counts"].items()) if res["status"] != "off_topic" else ""))
grid(ims, titles, cols=5, size=3.6, path=OUT / "new_photo_predictions.png")
""")

md(r"""
## 8. Saving the model and reloading it

The whole two-stage model is saved as one Python pickle, **`field_model.p`**: a plain dict holding the gate parameters and threshold, both ONNX networks as raw bytes, class names, thresholds, benchmark tables and library versions. Reloading needs only `pickle`, `numpy`, `scikit-learn` and `onnxruntime`.
""")
code(r"""
PICKLE_PATH = OUT / "field_model.p"
with open(PICKLE_PATH, "wb") as f:
    pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"saved {PICKLE_PATH} ({PICKLE_PATH.stat().st_size / 1e6:.1f} MB)")
assert PICKLE_PATH.stat().st_size < 100e6, "too big for GitHub"
""")
code(r"""
with open(PICKLE_PATH, "rb") as f:
    reloaded = pickle.load(f)
re_sessions = load_sessions(reloaded)
for p in demo:
    a, b = predict_field(Image.open(p), bundle, sessions), predict_field(Image.open(p), reloaded, re_sessions)
    assert (a["status"], a["counts"]) == (b["status"], b["counts"])
    print(f'{Path(p).name[:40]:40s} -> {b["status"]:12s} {b["counts"]}')
print("reloaded model reproduces the original predictions")
""")
code(r"""
summary = {"run_mode": RUN_MODE, "gpus": [torch.cuda.get_device_name(i) for i in range(N_GPU)], "best_gate": BEST_GATE, "best_detector": BEST_DET,
           "pickle_mb": PICKLE_PATH.stat().st_size / 1e6, "gate": gate_bench.reset_index().to_dict("records"),
           "detector": det_bench.reset_index().to_dict("records"), "versions": VERSIONS}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
for n in DETECTORS:
    shutil.copy(TRAINED[n][0], OUT / f"{n}_best.pt")
    for f in (RUNS / n).glob("*.png"): shutil.copy(f, OUT / f"{n}_{f.name}")
    for f in (RUNS / f"{n}_test").glob("*.png"): shutil.copy(f, OUT / f"{n}_test_{f.name}")
sorted(p.name for p in OUT.iterdir())
""")

md(r"""
## 8b. Testing the saved model inside the notebook

This section keeps evaluation self-contained. Choose one of the prepared held-out examples, or drag and drop one or more images into the uploader. The widget uses the **reloaded `field_model.p` from section 8**, then shows the relevance decision, human and animal counts, confidence score and annotated image without leaving the notebook.

The prepared gallery includes humans, sheep/cattle, empty fields and off-topic photos so an evaluator can test every output state immediately.
""")
code(r"""
N_PRESET = 3 if RUN_MODE == "full" else 1
human_examples = test[test.humans > 0].sort_values(["humans", "path"], ascending=[False, True]).path.head(N_PRESET).tolist()
animal_examples = test[test.animals > 0].sort_values(["animals", "path"], ascending=[False, True]).path.head(N_PRESET).tolist()
empty_examples = test[test["empty"]].sort_values("path").path.head(N_PRESET).tolist()
off_topic_examples = [(f"Off-topic ({source})", paths[0]) for source, paths in OFFTOPIC.items()]

assert len(human_examples) == len(animal_examples) == len(empty_examples) == N_PRESET
assert len(off_topic_examples) == len(OFFTOPIC)
PRESET_IMAGES = (
    [(f"Humans {i + 1}", p) for i, p in enumerate(human_examples)]
    + [(f"Sheep/cattle {i + 1}", p) for i, p in enumerate(animal_examples)]
    + [(f"Empty field {i + 1}", p) for i, p in enumerate(empty_examples)]
    + off_topic_examples
)
assert PRESET_IMAGES, "No prepared examples were found"

gallery_images = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for _, p in PRESET_IMAGES]
grid(gallery_images, [label for label, _ in PRESET_IMAGES], cols=4, size=3)
""")
code(r"""
def show_notebook_prediction(img, name):
    img = ImageOps.exif_transpose(img).convert("RGB")
    result = predict_field(img, reloaded, re_sessions)
    annotated = draw(img, preds=result["detections"])
    counts = result["counts"] or {"human": 0, "animal": 0}
    print(
        f"{name}\n"
        f"result: {result['status']} | humans: {counts.get('human', 0)} | "
        f"animals: {counts.get('animal', 0)} | relevance score: {result['gate_score']:.3f}"
    )
    preview = annotated.copy()
    preview.thumbnail((900, 650))
    display(preview)

selector = widgets.Dropdown(
    options=[(label, path) for label, path in PRESET_IMAGES],
    description="Preset:",
    layout=widgets.Layout(width="70%"),
)
run_preset = widgets.Button(description="Run preset", button_style="primary", icon="play")
uploader = widgets.FileUpload(
    accept="image/*",
    multiple=True,
    description="Drop / choose images",
    icon="upload",
    layout=widgets.Layout(width="260px"),
)
output = widgets.Output()

def on_run_preset(_):
    with output:
        clear_output(wait=True)
        label = next(label for label, path in PRESET_IMAGES if path == selector.value)
        show_notebook_prediction(Image.open(selector.value), label)

def uploaded_files(value):
    if isinstance(value, dict):  # ipywidgets 7
        return [(name, item["content"]) for name, item in value.items()]
    return [(item["name"], item["content"]) for item in value]  # ipywidgets 8

assert uploaded_files({"test.jpg": {"content": memoryview(b"abc")}})[0][0] == "test.jpg"
assert uploaded_files(({"name": "test.jpg", "content": memoryview(b"abc")},))[0][0] == "test.jpg"

def on_upload(change):
    files = uploaded_files(change["new"])
    if not files:
        return
    with output:
        clear_output(wait=True)
        for name, content in files:
            try:
                show_notebook_prediction(Image.open(io.BytesIO(bytes(content))), name)
            except Exception as exc:
                print(f"{name}: could not read image ({exc})")

run_preset.on_click(on_run_preset)
uploader.observe(on_upload, names="value")
display(widgets.VBox([
    widgets.HTML("<b>Prepared examples</b>"),
    widgets.HBox([selector, run_preset]),
    widgets.HTML("<b>Your images</b> — drag files onto the upload control or click it to browse."),
    uploader,
    output,
]))
""")

md(r"""
## 9. Optional extension: fine-tuning YOLO11s on hard examples

The detector from sections 5–6 already counts most test images exactly. The errors that remain fall into two groups: very small, faint people that are missed, and dark foliage in empty fields that occasionally scores as a "human". Both sit close to the 0.3 confidence cut-off, so even small pixel changes (±1–2 brightness levels, about what a different JPEG decoder produces) can flip the answer.

This section shows a route to improving both by training the chosen YOLO11s a little further (*fine-tuning*) on the cases it finds hard:

1. **More of the hard kind of data.** HERIDAL adds drone photos of wilderness with very small people, plus empty forest and rock tiles. It is split by location the same way as sections 3–4 (runs of 10 photos at one location form one group).
2. **Hard-example mining.** The trained YOLO11s is run on every *training* image. An image is marked **hard** if it is empty but the model sees anything with at least 0.15 confidence, or if its count at 0.3 confidence is wrong.
3. **Hard images repeated with tiny pixel changes.** Each hard image is added twice more, with ±3 pixel noise, a small brightness shift and JPEG re-compression, so the model can learn that such tiny changes must not change the answer.
4. **Gentle training.** It starts from the trained YOLO11s weights with a small learning rate (SGD, `lr0=0.002`), so it adjusts instead of forgetting what it already knows.

Only training images are mined and copied. Both models are then compared on the same test images: the section 4 test split plus the HERIDAL test split.
""")
code(r"""
import cv2

def heridal_group(stem):
    m = re.match(r"(?:train|valid|test)_([A-Za-z]+)_(\d+)", stem)
    return f"heridal_{m.group(1)}_{int(m.group(2)) // 10}" if m else "heridal_" + stem

def label_text(boxes):
    return "".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)

h_rec = [{**r, "group": heridal_group(r["stem"]), "stratum": "heridal"}
         for s in ("train", "valid", "test") for r in scan_yolo(ROOT["heridal"] / s / "images", ROOT["heridal"] / s / "labels", "heridal")]
if CFG["per_source_cap"]:
    h_rec = random.Random(SEED).sample(h_rec, min(CFG["per_source_cap"], len(h_rec)))
by_path.update({r["path"]: r for r in h_rec})
hdf = pd.DataFrame([{"path": r["path"], "stratum": r["stratum"], "group": r["group"],
                     "humans": int((r["boxes"][:, 0] == 0).sum()), "animals": 0} for r in h_rec])
hdf["empty"] = hdf.humans == 0
hdf["split"] = grouped_split(hdf)
assert hdf.groupby("group").split.nunique().max() == 1, "a group leaked across splits"
all9 = pd.concat([df, hdf], ignore_index=True)

FT, HARD_EMPTY_CONF, COUNT_CONF, HARD_COPIES = "yolo11s_ft", 0.15, 0.3, 2
FT_DIR = SCRATCH / "yolo_ft"; shutil.rmtree(FT_DIR, ignore_errors=True)
shutil.copytree(YOLO_DIR, FT_DIR, symlinks=True)
for c in FT_DIR.rglob("*.cache"): c.unlink()
for row in hdf.itertuples():
    r = by_path[row.path]; name = f'heridal_{r["stem"]}'
    os.symlink(row.path, FT_DIR / "images" / row.split / (name + Path(row.path).suffix.lower()))
    (FT_DIR / "labels" / row.split / (name + ".txt")).write_text(label_text(r["boxes"]))
FT_YAML = FT_DIR / "data.yaml"; FT_YAML.write_text(DATA_YAML.read_text().replace(str(YOLO_DIR), str(FT_DIR)))
hdf.groupby("split").agg(images=("path", "size"), groups=("group", "nunique"), humans=("humans", "sum"), empty=("empty", "sum")).loc[["train", "val", "test"]]
""")
code(r"""
def perturb_jpeg(path, rng):
    a = cv2.imread(path).astype(np.int16)
    a = a + rng.integers(-3, 4) * 4 + rng.integers(-3, 4, a.shape)
    ok, enc = cv2.imencode(".jpg", np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 96))])
    return enc.tobytes()

base = YOLO(TRAINED["yolo11s"][0])
tr = all9[all9.split == "train"].copy()
tr_pred = predict_counts(base, tr.path.tolist())
tr["max_conf"] = [float(p[:, 1].max()) if len(p) else 0.0 for p in tr_pred]
tr["false_alarm"] = tr["empty"] & (tr.max_conf >= HARD_EMPTY_CONF)
tr["wrong_count"] = ~tr["empty"] & (counts_at(tr_pred, COUNT_CONF) != tr[["humans", "animals"]].to_numpy()).any(1)
tr["hard"] = tr.false_alarm | tr.wrong_count

rng = np.random.default_rng(SEED)
for row in tr[tr.hard].itertuples():
    r = by_path[row.path]; name = f'{r["source"]}_{r["stem"]}'
    for k in range(HARD_COPIES):
        (FT_DIR / "images" / "train" / f"{name}_hard{k}.jpg").write_bytes(perturb_jpeg(row.path, rng))
        (FT_DIR / "labels" / "train" / f"{name}_hard{k}.txt").write_text(label_text(r["boxes"]))
print("fine-tune train images:", len(list((FT_DIR / "images" / "train").iterdir())))
tr.groupby("stratum").agg(train_images=("path", "size"), empty=("empty", "sum"), false_alarms=("false_alarm", "sum"),
                          wrong_counts=("wrong_count", "sum"), hard=("hard", "sum"))
""")
code(r"""
show = pd.concat([tr[tr.false_alarm].sort_values("max_conf", ascending=False).head(4), tr[tr.wrong_count & (tr.stratum != "heridal")].head(2),
                  tr[tr.wrong_count & (tr.stratum == "heridal")].head(2)])
ims = []
for p in show.path:
    res = base.predict(p, imgsz=CFG["imgsz"], conf=HARD_EMPTY_CONF, verbose=False)[0]
    ims.append(draw(p, by_path[p]["boxes"], preds=[{"xyxy": b} for b in res.boxes.xyxy.cpu().numpy().tolist()]))
grid(ims, [("false alarm on empty" if fa else "wrong count") + f" ({s})" for fa, s in zip(show.false_alarm, show.stratum)], path=OUT / "hard_examples.png")
""")
code(r"""
FT_CFG = dict(full=dict(epochs=30, patience=8, hours=1.5), smoke=dict(epochs=1, patience=1, hours=0.1))[RUN_MODE]

def finetune():
    args = dict(data=str(FT_YAML), imgsz=CFG["imgsz"], epochs=FT_CFG["epochs"], patience=FT_CFG["patience"], time=FT_CFG["hours"],
                batch=CFG["batch"]["yolo11s"], device=DEVICE, workers=CFG["workers"], seed=SEED, project=str(RUNS), name=FT, exist_ok=True,
                flipud=0.5, fliplr=0.5, degrees=10, mixup=0.1, close_mosaic=5, plots=True, verbose=False,
                optimizer="SGD", lr0=0.002, lrf=0.2, warmup_epochs=1)
    cmd = ["yolo", "detect", "train", f"model={TRAINED['yolo11s'][0]}"] + [f"{k}={v}" for k, v in args.items()]
    t0 = time.time()
    with open(OUT / f"train_{FT}.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{FT}: exit {rc}")
    assert rc == 0, open(OUT / f"train_{FT}.log").read()[-3000:]
    return RUNS / FT / "weights" / "best.pt", (time.time() - t0) / 60

TRAINED[FT] = reuse_detector(FT, w) if REUSE and (w := find_weights(FT)) else finetune()
shutil.copy(TRAINED[FT][0], OUT / f"{FT}_best.pt")
""")
code(r"""
def noisy_bgr(path, rng, amp=2):
    a = cv2.imread(path).astype(np.int16)   # same decoder Ultralytics uses for file paths
    return np.clip(a + rng.integers(-amp, amp + 1, a.shape), 0, 255).astype(np.uint8)

def predict_counts_noisy(model, paths, rng, conf_floor=0.05):
    out = []
    for i in range(0, len(paths), 32):
        batch = [noisy_bgr(p, rng) for p in paths[i:i + 32]]
        for res in model.predict(batch, imgsz=CFG["imgsz"], conf=conf_floor, device=DEVICE.split(",")[0] if N_GPU else "cpu", verbose=False):
            out.append(np.c_[res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()])
    return out

v9, t9 = all9[all9.split == "val"], all9[all9.split == "test"]
vy9, ty9 = v9[["humans", "animals"]].to_numpy(), t9[["humans", "animals"]].to_numpy()
src = np.where(t9.stratum == "heridal", "HERIDAL", "SARD+WAID"); empty9 = ty9.sum(1) == 0
ft_rows = []
for n in ("yolo11s", FT):
    model = YOLO(TRAINED[n][0])
    m = model.val(data=str(FT_YAML), split="test", imgsz=CFG["imgsz"], batch=16, device=DEVICE.split(",")[0] if N_GPU else "cpu",
                  project=str(RUNS), name=f"{n}_ft_test", exist_ok=True, plots=False, verbose=False)
    vpred = predict_counts(model, v9.path.tolist())
    conf = float(min(CONF_GRID, key=lambda c: np.abs(counts_at(vpred, c) - vy9).sum()))
    tc = counts_at(predict_counts(model, t9.path.tolist()), conf); exact = (tc == ty9).all(1)
    stable = (counts_at(predict_counts_noisy(model, t9.path.tolist(), np.random.default_rng(SEED)), conf) == tc).all(1)
    ft_rows.append({"model": n, "mAP50": m.box.map50, "mAP50-95": m.box.map, "mAP50 human": dict(zip(m.box.ap_class_index, m.box.ap50)).get(0, np.nan),
                    "count exact": exact.mean(), **{f"count exact {s}": exact[src == s].mean() for s in ("SARD+WAID", "HERIDAL")},
                    "count MAE human": np.abs(tc - ty9)[:, 0].mean(), "empty-field acc": (tc[empty9].sum(1) == 0).mean(),
                    **{f"empty-field acc {s}": (tc[empty9 & (src == s)].sum(1) == 0).mean() for s in ("SARD+WAID", "HERIDAL")},
                    "noise-stable counts": stable.mean(), "conf": conf})
ft_bench = pd.DataFrame(ft_rows).set_index("model")
ft_bench.to_csv(OUT / "benchmark_finetune.csv")
summary["finetune_experiment"] = ft_bench.reset_index().to_dict("records")
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
ft_bench.round(3).T
""")
md(r"""
### 9a. Results and recommended next steps

**Gains from fine-tuning** (same test images for both models):

- **Detection quality:** mAP50 rises from 0.792 to 0.873 and mAP50-95 from 0.488 to 0.517.
- **Faint people:** exact counts on the HERIDAL test images rise from 25% to 40%.
- **Humans:** human mAP50 rises from 0.644 to 0.799, and the mean human count error drops from 0.54 to 0.32.

**Held steady:** on the original SARD+WAID test images, exact counts (85.9% against 86.3%) and empty-field accuracy (98.8% against 99.4%) stay at about the same level, as does stability under ±2 pixel noise across all test images (97.0% against 97.3%).

**Recommended next steps.** In the remaining cases, faint people and dark leaf patches still get similar confidences (about 0.25–0.50). These steps target that directly:

1. **More empty-foliage negatives**, so dark vegetation is learned as background.
2. **A higher input resolution** (for example 960 or 1280 px), so faint people cover more pixels.
3. **Per-class confidence thresholds**, calibrated on the validation split.

The YOLO11s chosen in section 6 remains the model saved in `field_model.p`. The fine-tuned weights (`yolo11s_ft_best.pt`) are kept as the starting point for these steps.
""")

nb = nbf.v4.new_notebook(cells=CELLS, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "field_entity_model.ipynb"
nbf.write(nb, out)
print("wrote", out)
