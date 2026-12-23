
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, ViTForImageClassification

# Model repository
MODEL_ID = "Faryalofficial/fabric-defect-vit"

# Page configuration
st.set_page_config(
    page_title="Fabric Defect Detection",
    page_icon="🧵",
    layout="centered"
)

# Load model and processor
@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

st.title("🧵 Fabric Defect Classification")
st.write("AI-powered fabric defect detection using Vision Transformer (ViT).")

with st.spinner("Loading AI model..."):
    processor, model = load_model()

st.success("AI Model Loaded Successfully!")

uploaded_file = st.file_uploader(
    "Upload a fabric image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Fabric Image", use_container_width=True)

    if st.button("Analyze Fabric"):
        with st.spinner("Analyzing fabric..."):
            inputs = processor(images=image, return_tensors="pt")

            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = F.softmax(outputs.logits, dim=1)[0]

            predicted_id = int(torch.argmax(probabilities))
            predicted_class = model.config.id2label[predicted_id]
            confidence = float(probabilities[predicted_id]) * 100

        st.subheader("Prediction Result")
        st.success(f"Predicted Class: {predicted_class}")
        st.metric("Confidence Score", f"{confidence:.2f}%")

        st.subheader("All Class Probabilities")
        for class_id, probability in enumerate(probabilities):
            class_name = model.config.id2label[class_id]
            st.write(f"{class_name}: {probability.item() * 100:.2f}%")
            st.progress(float(probability))

