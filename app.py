import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

st.set_page_config(page_title="Emotion Detector", page_icon="😊")

st.title("😊 Real-Time Emotion Recognition")
st.write("Show your face to the camera!")

# Load model
@st.cache_resource
def load_emotion_model():
    model_path = 'fer_final_model.h5'
    if not os.path.exists(model_path):
        st.error(f"Model file '{model_path}' not found!")
        st.stop()
    return load_model(model_path)

model = load_emotion_model()

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
emoji_map = {'Angry': '😠', 'Disgust': '🤢', 'Fear': '😨', 'Happy': '😊', 'Sad': '😢', 'Surprise': '😲', 'Neutral': '😐'}

# Camera input
camera_image = st.camera_input("Take a picture")

if camera_image:
    image = Image.open(camera_image)
    
    # Convert to grayscale and resize
    img_array = np.array(image)
    if len(img_array.shape) == 3:
        gray = np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        gray = img_array
    
    from PIL import Image as PILImage
    gray = PILImage.fromarray(gray.astype('uint8'))
    gray = gray.resize((48, 48))
    gray = np.array(gray)
    gray = gray / 255.0
    gray = gray.reshape(1, 48, 48, 1)
    
    predictions = model.predict(gray)
    emotion_idx = np.argmax(predictions[0])
    emotion = emotion_labels[emotion_idx]
    confidence = np.max(predictions[0]) * 100
    
    st.success(f"### {emoji_map[emotion]} Detected Emotion: **{emotion}**")
    st.info(f"Confidence: **{confidence:.1f}%**")
    
    st.write("### Confidence Scores:")
    for i, (label, score) in enumerate(zip(emotion_labels, predictions[0])):
        st.progress(float(score), text=f"{emoji_map[label]} {label}: {score*100:.1f}%")