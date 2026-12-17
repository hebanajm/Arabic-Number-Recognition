"""Phase 4 application: read a handwritten Arabic-Indic number from an image.

    streamlit run app/app.py

Recognition is Person 2's pipeline, unchanged in shape:
    predict_number(image, predictor)
so any model that exposes predict_digit(img28) plugs in through the dropdown.
The dropdown itself comes from predictors.py (Person 3), which only lists models whose
weights are actually on disk.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.segmentation import predict_number_lines, to_arabic_indic, to_int  # noqa: E402
from preprocessing.preprocess import preprocess_digit_crop                 # noqa: E402
from predictors import available_models, make_predictor                    # noqa: E402

st.set_page_config(page_title="Arabic-Indic number reader", layout="wide")
st.title("Arabic-Indic handwritten number reader")

names = available_models()
if not names:
    st.error("No model weights in models/. Expected models/custom_cnn_best.pt "
             "(Person 3) or models/transfer_resnet18_best.pt (Person 4). See README.")
    st.stop()

choice = st.selectbox("Model", names)


@st.cache_resource
def get_predictor(name):
    return make_predictor(name)


predictor = get_predictor(choice)

up = st.file_uploader("Upload a photo of a handwritten number",
                      type=["png", "jpg", "jpeg", "bmp"])
if up is None:
    st.info("Upload an image to start. A photo of one line of digits works best.")
    st.stop()

import cv2  # noqa: E402

data = np.frombuffer(up.read(), dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
if image is None:
    st.error("Could not read that file as an image.")
    st.stop()

lines, result = predict_number_lines(image, predictor, batch=True)
labels = [lab for line in lines for lab in line["labels"]]

left, right = st.columns(2)
with left:
    st.subheader("Input")
    st.image(image, width="stretch", clamp=True)
with right:
    st.subheader("Processed image (deskewed, binarised)")
    st.image(result.gray, width="stretch", clamp=True)

st.subheader("Detected digits")
if not result.crops:
    st.warning("No digits found. Try a sharper photo with more contrast.")
else:
    cols = st.columns(min(8, len(result.crops)))
    for i, (crop, lab) in enumerate(zip(result.crops, labels)):
        with cols[i % len(cols)]:
            st.image(preprocess_digit_crop(crop), width=84, clamp=True,
                     caption=f"{i + 1}: {to_arabic_indic(lab)}")

st.markdown("### Recognised numbers")
if not lines:
    st.warning("No digits found.")
else:
    for line in lines:
        st.markdown(f"<div style='direction:rtl;font-size:48px'>"
                    f"{line['text']}</div>", unsafe_allow_html=True)
    st.caption(f"{len(lines)} line(s), {len(result.crops)} digits | "
               f"skew corrected: {result.angle:.1f} degrees | model: {choice}")

with st.expander("Details"):
    st.write({"boxes": result.count, "angle": result.angle, "split": result.n_split,
              "merged": result.n_merged,
              "ascii": [to_int(line["text"]) for line in lines]})
