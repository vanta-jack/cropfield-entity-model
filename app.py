"""Streamlit demo: upload a photo, get human and animal counts from a low-altitude drone view."""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from field_model import load, predict

ROOT = Path(__file__).parent
COLORS = {"human": (230, 57, 70), "animal": (255, 183, 3)}

st.set_page_config(page_title="Field Entity Model", layout="wide")


@st.cache_resource
def model():
    return load(ROOT / "models" / "field_model.p")


def draw(img, boxes):
    img = img.copy(); d = ImageDraw.Draw(img); w = max(2, img.width // 300)
    for label, conf, (x1, y1, x2, y2) in boxes:
        d.rectangle([x1, y1, x2, y2], outline=COLORS[label], width=w)
        d.text((x1 + 2, max(0, y1 - 12)), f"{label} {conf:.2f}", fill=COLORS[label])
    return img


bundle, gate_sess, det_sess = model()
st.title("Field Entity Model")
st.write("Upload a **low-altitude drone photo** of a field. The model counts **humans** and **unwanted animals** "
         "(sheep and cattle), says when the field is **empty**, and rejects photos that aren't a drone view (selfies, street photos, close-ups).")

with st.sidebar:
    st.header("Model")
    st.write(f"Gate: **{bundle['gate']['method']}** on MobileNetV3-Large embeddings")
    st.write(f"Detector: **{bundle['detector']['name']}** at confidence {bundle['detector']['conf']}")
    det = pd.DataFrame(bundle["benchmarks"]["detector"]).set_index("model")
    st.caption("Detector benchmark (held-out test split)")
    st.dataframe(det[["mAP50", "mAP50-95", "count exact", "empty-field acc", "CPU ms/img"]].round(3))
    gate = pd.DataFrame(bundle["benchmarks"]["gate"]).set_index("method")
    st.caption("Gate benchmark (held-out test split)")
    st.dataframe(gate[["in-domain pass", "off-topic reject", "AUROC"]].round(3))
    st.caption(f"Trained {bundle['created']}")

samples = sorted((ROOT / "samples").glob("*.jpg"))
upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
names = ["(none)"] + [p.stem.replace("_", " ") for p in samples]
wanted = st.query_params.get("sample", "").replace("_", " ")
choice = st.selectbox("…or try a sample", names, index=names.index(wanted) if wanted in names else 0)
src = upload or (samples[[p.stem.replace("_", " ") for p in samples].index(choice)] if choice != "(none)" else None)

if src is not None:
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    status, score, counts, boxes = predict(img, bundle, gate_sess, det_sess)
    left, right = st.columns([3, 2])
    left.image(draw(img, boxes), width="stretch")
    with right:
        if status == "off_topic":
            st.error("**Off-topic:** this doesn't look like a low-altitude drone view, so nothing was counted.")
        elif status == "empty_field":
            st.success("**Empty field:** no humans or animals found.")
        else:
            st.warning("**Detected** entities in the field.")
        if status != "off_topic":
            a, b = st.columns(2)
            a.metric("Humans", counts["human"]); b.metric("Animals", counts["animal"])
        st.caption(f"Gate distance {score:.1f} (threshold {bundle['gate']['threshold']:.1f}; higher means less like the drone training photos)")
