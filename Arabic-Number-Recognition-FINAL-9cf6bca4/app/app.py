"""Phase 4 application: read a handwritten Arabic-Indic number from a photo or the camera.

    streamlit run app/app.py

Recognition is Person 2's pipeline, unchanged in shape:
    predict_number_lines(image, predictor)
so any model that exposes predict_digit(img28) plugs in. The model list comes from
predictors.py (Person 3), which only lists models whose weights are actually on disk.

The app shows the original image with the detected digit boxes drawn on it, each crop with
its label and confidence, and every available model reading the same segmentation side by
side - the same fair comparison the report makes, live.
"""
from __future__ import annotations
import os
import sys

import cv2
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.segmentation import predict_number_lines, to_arabic_indic, to_int  # noqa: E402
from preprocessing.preprocess import preprocess_digit_crop                    # noqa: E402
from predictors import available_models, make_predictor                       # noqa: E402

st.set_page_config(page_title="Arabic-Indic number reader", layout="wide")
st.title("Arabic-Indic handwritten number reader")
st.caption("Upload a photo or take one with the camera. Each written line is read as one number.")

# A hosted deployment ships the small weights only: the 44.8 MB ResNet18
# checkpoint is rebuilt from its 24 KB head on first run. Local runs already
# have the full checkpoint, so this is a no-op there.
# ---------------------------------------------------------------- model bootstrap
# A hosted deployment ships the small weights only: the 44.8 MB ResNet18 checkpoint is
# rebuilt from its 24 KB head on first run, because the head is the only part that was
# ever trained. Locally the full checkpoint is already on disk and this does nothing.
_MODELS = os.path.join(ROOT, "models")
_FULL = os.path.join(_MODELS, "transfer_resnet18_best.pt")
_HEAD = os.path.join(_MODELS, "transfer_head.pt")


def build_transfer_checkpoint():
    """Rebuild models/transfer_resnet18_best.pt from models/transfer_head.pt."""
    if os.path.isfile(_FULL):
        return True, "already present"
    if not os.path.isfile(_HEAD):
        return False, "models/transfer_head.pt is missing"
    try:
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # ~45 MB download
        model.fc = nn.Linear(model.fc.in_features, 10)
        model.fc.load_state_dict(torch.load(_HEAD, map_location="cpu"))
        torch.save(model.state_dict(), _FULL)
    except Exception as exc:
        return False, str(exc)
    return True, f"built from the head file ({os.path.getsize(_FULL) / 1e6:.1f} MB)"


if not os.path.isfile(_FULL):
    with st.spinner("Preparing the transfer-learning model (first run only)…"):
        _ok, _msg = build_transfer_checkpoint()
    if not _ok:
        st.warning(f"Transfer model unavailable: {_msg}")

names = available_models()
if not names:
    st.error("No model weights in models/. Expected models/custom_cnn_best.pt "
             "(Person 3) or models/transfer_resnet18_best.pt (Person 4). See README.")
    st.stop()


def show(img, **kw):
    """st.image that works on old and new Streamlit (width vs use_container_width)."""
    try:
        st.image(img, width="stretch", **kw)
    except Exception:
        st.image(img, use_container_width=True, **kw)


@st.cache_resource
def get_predictor(name):
    return make_predictor(name)


def read(image, name):
    """Segment once per model and return (lines, segmentation, {crop index: confidence})."""
    predictor = get_predictor(name)
    lines, result = predict_number_lines(image, predictor, batch=True)
    confs = {}
    try:
        idx = [i for line in lines for i in line["indices"]]
        if idx:
            crops = [preprocess_digit_crop(result.crops[i]) for i in idx]
            confs = dict(zip(idx, [float(c) for _, c in predictor.predict_digits_conf(crops)]))
    except Exception:
        confs = {}
    return lines, result, confs


def draw_boxes(image, result, lines):
    """The original photo with every detected digit boxed and numbered in reading order."""
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    boxes = result.to_original_boxes()
    order = [i for line in lines for i in line["indices"]] or list(range(len(boxes)))
    h = image.shape[0]
    thick = max(2, int(round(h / 400)))
    fs = max(0.5, h / 1400.0)
    for n, i in enumerate(order, start=1):
        if i >= len(boxes):
            continue
        b = boxes[i]
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 200, 0), thick)
        cv2.putText(out, str(n), (b.x, max(0, b.y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (0, 160, 0), thick, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def to_image(uploaded):
    data = np.frombuffer(uploaded.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


source = st.radio("Image source", ["Upload a photo", "Use the camera"], horizontal=True)
if source == "Upload a photo":
    uploaded = st.file_uploader("A photo of handwritten Arabic-Indic digits",
                                type=["png", "jpg", "jpeg", "bmp"])
else:
    uploaded = st.camera_input("Hold the paper up to the camera and take the photo")

if uploaded is None:
    st.info("Waiting for an image. One line of digits per row works best.")
    st.stop()

image = to_image(uploaded)
if image is None:
    st.error("Could not read that file as an image.")
    st.stop()

readings = {}
result = None
for name in names:
    lines, res, confs = read(image, name)
    readings[name] = (lines, confs)
    result = res

left, right = st.columns(2)
with left:
    st.subheader("Detected digits")
    if not result.boxes:
        st.warning("No digits found. Try a sharper photo with more contrast.")
        show(image, clamp=True)
    else:
        show(draw_boxes(image, result, readings[names[0]][0]))
        st.caption(f"{result.count} digit(s) found | skew corrected: {result.angle:.1f} degrees")
with right:
    st.subheader("Processed image (deskewed, binarised)")
    show(result.gray, clamp=True)

def flat(lines, confs):
    """Every digit in reading order as (crop index, label, confidence or None)."""
    out = []
    for line in lines:
        for pos, i in enumerate(line["indices"]):
            out.append((i, line["labels"][pos], confs.get(i)))
    return out


st.subheader("Each digit")
per_model = {n: flat(readings[n][0], readings[n][1]) for n in names}
if not result.crops or not any(per_model.values()):
    st.warning("No digits found. Try a sharper photo with more contrast.")
else:
    width = max(len(v) for v in per_model.values())
    cols = st.columns(min(10, width))
    for k in range(width):
        parts = []
        for n in names:
            v = per_model[n]
            if k < len(v):
                _, lab, conf = v[k]
                parts.append(to_arabic_indic(lab) +
                             (f" {conf * 100:.0f}%" if conf is not None else ""))
        crop_i = per_model[names[0]][k][0]
        with cols[k % len(cols)]:
            st.image(preprocess_digit_crop(result.crops[crop_i]), width=84, clamp=True,
                     caption=f"{k + 1}: " + " / ".join(parts))

st.subheader("Models compared")
cols = st.columns(len(names))
for col, name in zip(cols, names):
    lines, confs = readings[name]
    with col:
        st.markdown(f"**{name}**")
        if not lines:
            st.write("no digits")
            continue
        for line in lines:
            st.markdown(f"<div style='direction:rtl;font-size:40px'>{line['text']}</div>",
                        unsafe_allow_html=True)
        vals = [confs[i] for line in lines for i in line["indices"] if i in confs]
        if vals:
            st.caption(f"mean confidence {100 * sum(vals) / len(vals):.1f}% | "
                       f"{len(vals)} digit(s)")
        st.caption("ASCII: " + ", ".join(str(to_int(line["text"])) for line in lines))

with st.expander("Details"):
    st.write({"boxes": result.count, "angle": result.angle, "split": result.n_split,
              "merged": result.n_merged,
              "models": {n: {"lines": len(readings[n][0]),
                             "digits": sum(len(l["indices"]) for l in readings[n][0])}
                         for n in names}})
