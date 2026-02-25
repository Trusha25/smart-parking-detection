import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------------
# Load trained model
# -------------------------------
model = tf.keras.models.load_model("parking_model.h5")

st.set_page_config(page_title="Smart Parking System", layout="centered")

st.title("🚗 Smart Parking Detection System")

TOTAL_SLOTS = 10
st.markdown(f"### 🅿️ Total Parking Slots: {TOTAL_SLOTS}")

# -------------------------------
# File Upload
# -------------------------------
uploaded_files = st.file_uploader(
    "Upload slot images (Max 10)",
    type=["jpg", "png", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:

    occupied = 0

    for file in uploaded_files:
        image = Image.open(file).convert("RGB")
        image = image.resize((224, 224))
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array)[0][0]

        # 🔥 IMPORTANT FIX:
        # If class_indices was {'car': 0, 'not_car': 1}
        # then prediction < 0.5 means CAR
        if prediction < 0.5:
            occupied += 1

    # Prevent overflow
    if occupied > TOTAL_SLOTS:
        occupied = TOTAL_SLOTS

    available = TOTAL_SLOTS - occupied

    # -------------------------------
    # Display Dashboard
    # -------------------------------
    st.markdown("## 📊 Parking Status")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Slots", TOTAL_SLOTS)
    col2.metric("Occupied Slots", occupied)
    col3.metric("Available Slots", available)

    # -------------------------------
    # Status Message
    # -------------------------------
    if available == 0:
        st.error("❌ Parking Full - No More Slots Available")
    else:
        st.success("🟢 Parking Space Available")