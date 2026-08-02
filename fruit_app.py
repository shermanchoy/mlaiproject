import json

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = "models/mobilenetv2_fruit.keras"
CLASS_INDICES_PATH = "models/class_indices.json"
IMG_SIZE = (224, 224)


@st.cache_resource
def load_fruit_model():
    model = load_model(MODEL_PATH)
    with open(CLASS_INDICES_PATH) as f:
        class_indices = json.load(f)
    index_to_class = {v: k for k, v in class_indices.items()}
    return model, index_to_class


def predict(model, index_to_class, image: Image.Image):
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    probs = model.predict(array)[0]
    predicted_index = int(np.argmax(probs))
    return index_to_class[predicted_index], probs


st.set_page_config(page_title="Fruit Classifier", page_icon="🍎")
st.title("🍎🍐🐉 Fruit Classifier")
st.caption("Apple / Pear / Dragonfruit — real-time image recognition (ET0732 Mini Project)")

model, index_to_class = load_fruit_model()
class_names = [index_to_class[i] for i in range(len(index_to_class))]

tab_camera, tab_upload = st.tabs(["📷 Live Camera", "🖼️ Upload Image"])

image = None

with tab_camera:
    camera_file = st.camera_input("Take a photo of the fruit")
    if camera_file is not None:
        image = Image.open(camera_file)

with tab_upload:
    uploaded_file = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)

if image is not None:
    st.image(image, caption="Input image", width=300)

    label, probs = predict(model, index_to_class, image)

    st.subheader(f"Prediction: **{label.upper()}**")
    st.write(f"Confidence: {probs[np.argmax(probs)] * 100:.2f}%")

    st.bar_chart({name: float(prob) for name, prob in zip(class_names, probs)})
else:
    st.info("Take a photo or upload an image to classify it as apple, pear, or dragonfruit.")
