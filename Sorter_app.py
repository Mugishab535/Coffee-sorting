import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="AI Coffee Bean Sorter", page_icon="☕")
st.title("☕ Coffee Bean Classification System")
st.markdown("Upload a photo of a coffee bean to detect its category.")

# 2. Load the Model (Cached to stay fast)
@st.cache_resource
def load_coffee_model():
    # Ensure 'coffee_sorter_model.h5' is in the same folder as this script
    model = tf.keras.models.load_model('coffee_sorter_model.h5')
    return model

model = load_coffee_model()
class_names = ['defect', 'longbelly', 'peabelly', 'premium']

# 3. Image Upload Section
uploaded_file = st.file_uploader("Choose a bean image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # 4. Preprocessing & Prediction
    with st.spinner('Analyzing bean quality...'):
        # Prepare image for the model
        img = image.resize((224, 224))
        img_array = tf.keras.utils.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        result = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)

    # 5. Output Results
    st.success(f"Prediction: **{result.upper()}**")
    st.info(f"Confidence Level: {confidence:.2f}%")
    
    # Visual progress bar for confidence
    st.progress(int(confidence))

