from __future__ import annotations

from pathlib import Path

import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from digit_classifier import predict_digit


MODEL_PATH = Path(__file__).parent / "models" / "digit_classifier.keras"


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first with: python train.py"
        )
    return tf.keras.models.load_model(MODEL_PATH)


st.set_page_config(page_title="Digit Classifier", page_icon="🔢", layout="centered")
st.title("Handwritten Digit Classifier")
st.write(
    "Upload an image of one handwritten digit. The model will normalize the image "
    "and predict a digit from **0 to 9**."
)
st.caption("Best results: one large, clearly written digit against a plain background.")

try:
    model = load_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a digit image",
    type=("png", "jpg", "jpeg", "bmp", "webp"),
    help="Supports light or dark backgrounds and common image formats.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        digit, confidence, predictions = predict_digit(model, image)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"Could not classify this image: {error}")
    else:
        left, right = st.columns(2)
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            st.metric("Predicted digit", digit, f"{confidence:.1%} confidence")
            st.write("Other likely digits")
            for label, probability in predictions[1:]:
                st.write(f"**{label}** — {probability:.1%}")
