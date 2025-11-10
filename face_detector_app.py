# face_detector_app.py

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import requests

# --- Page Configuration ---
st.set_page_config(page_title="Face Detector", page_icon="🙂")

# --- Constants ---
# The name of the model file we need
CASCADE_FILE = 'haarcascade_frontalface_default.xml'
# The official URL to download it from
MODEL_URL = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'

# --- Function to Download the Model ---
def download_model(url, filename):
    """
    Downloads the model file from the URL if it doesn't already exist in the folder.
    """
    if not os.path.exists(filename):
        st.info(f"Model file '{filename}' not found. Downloading...")
        try:
            with st.spinner("Downloading... this may take a moment."):
                response = requests.get(url, stream=True)
                response.raise_for_status() # Check for download errors
                
                with open(filename, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            st.success("Model downloaded successfully!")
            # Rerun the app to load the model now that the file exists
            st.rerun()
        except Exception as e:
            st.error(f"Failed to download the model file. Error: {e}")
            st.stop()

# --- Function to Load the Model Safely ---
@st.cache_resource # This decorator makes the app faster by not reloading the model every time
def load_cascade():
    """Loads the cascade classifier, ensuring it's not corrupted."""
    cascade = cv2.CascadeClassifier(CASCADE_FILE)
    if cascade.empty():
        st.error(f"FATAL ERROR: Could not load the cascade classifier from '{CASCADE_FILE}'.")
        st.info("The file may be corrupted. Please delete it and rerun the app to download it again.")
        st.stop()
    return cascade

# --- Main App Logic ---

# 1. First, make sure the model file is present. If not, download it.
download_model(MODEL_URL, CASCADE_FILE)

# 2. Now that we know the file exists, load the classifier model.
face_cascade = load_cascade()

# --- Function to Detect Faces in an Image ---
def detect_faces(image):
    # Convert the user's uploaded image to a format OpenCV can use
    img_array = np.array(image.convert('RGB'))
    # Convert to grayscale for better detection
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Perform the face detection
    faces = face_cascade.detectMultiScale(
        image=gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
    )
    
    # Draw a blue rectangle around each face found
    for (x, y, w, h) in faces:
        cv2.rectangle(img_array, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
    # Convert the image back to a format Streamlit can display
    return Image.fromarray(img_array), len(faces)

# --- Website User Interface ---
st.title("🙂 Face Detection App")
st.write("Upload an image, and this app will draw boxes around the detected faces.")

# The file uploader widget
uploaded_file = st.file_uploader("Choose an image (JPG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # If a user has uploaded a file:
    image = Image.open(uploaded_file)
    
    st.header("Original Image")
    st.image(image, caption='The image you uploaded.', use_column_width=True)
    st.divider() # A visual separator line
    
    # A button to start the detection process
    if st.button("Detect Faces", type="primary", use_container_width=True):
        with st.spinner("Processing your image..."):
            result_image, num_faces = detect_faces(image)
        
        st.header("Image with Detected Faces")
        st.image(result_image, caption=f'Found {num_faces} face(s).', use_column_width=True)