import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from llm.advisor import get_ai_advice

MODEL_PATH = "models/plant_model.keras"
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input


def make_readable_name(class_name):
    return class_name.replace("___", " ").replace("_", " ").title()


st.set_page_config(
    page_title="Plant Disease AI Detector",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Detection AI System")
st.write("Upload a plant leaf image. The system will detect disease and provide AI-based advice.")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()

uploaded_file = st.file_uploader(
    "Upload leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    if st.button("Predict Disease"):
        img = image.resize(IMG_SIZE)

        # MobileNetV2 preprocessing: do not divide by 255 here
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        prediction = model.predict(img_array)

        predicted_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction) * 100)

        disease_name = CLASS_NAMES[predicted_index]
        readable_disease_name = make_readable_name(disease_name)

        st.subheader("Prediction Result")
        st.success(f"Disease: {readable_disease_name}")
        st.info(f"Confidence: {confidence:.2f}%")

        st.subheader("AI Explanation and Treatment Advice")
        advice = get_ai_advice(disease_name, confidence)
        st.markdown(advice)

        with st.expander("Show prediction probabilities"):
            for class_name, prob in zip(CLASS_NAMES, prediction[0]):
                st.write(f"{make_readable_name(class_name)}: {prob * 100:.2f}%")