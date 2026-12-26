"""Streamlit app: upload a handwritten digit image and classify it."""
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, ImageFilter

MODEL_PATH = Path("models/mnist_cnn.keras")

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="🔢")
st.title("🔢 Handwritten Digit Recognizer")
st.write("Upload an image containing one handwritten digit (0–9).")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_image(image: Image.Image) -> np.ndarray:
    """Convert an uploaded image into an MNIST-like 28x28 grayscale image."""
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    # MNIST uses a dark background and a bright digit.
    arr = np.asarray(image)
    if arr.mean() > 127:
        image = ImageOps.invert(image)

    # Remove faint background noise, then fit the digit into a centered square.
    image = image.point(lambda p: 255 if p > 80 else 0)
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2
    canvas.paste(image, (x, y))
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.3))
    return np.asarray(canvas, dtype="float32")[None, ..., None] / 255.0

model = load_model()
if model is None:
    st.warning("The trained model was not found. First run: python train.py")
else:
    uploaded = st.file_uploader("Choose a digit image", type=["png", "jpg", "jpeg"])
    if uploaded:
        original = Image.open(uploaded).convert("RGB")
        st.image(original, caption="Uploaded image", width=220)
        processed = prepare_image(original)
        probabilities = model.predict(processed, verbose=0)[0]
        prediction = int(np.argmax(probabilities))
        st.success(f"Prediction: **{prediction}**")
        st.write(f"Model confidence: **{probabilities[prediction] * 100:.2f}%**")
        st.bar_chart({str(i): float(probabilities[i]) for i in range(10)})
        st.caption("Tip: use a clear, centered image containing one dark digit on a light background or vice versa.")
