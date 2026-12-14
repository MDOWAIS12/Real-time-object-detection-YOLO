import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Object Detection")
st.title("Real-Time Object Detection with YOLO")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")  # smallest model, fits free hosting

model = load_model()

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
cam = st.camera_input("...or take a photo with your webcam")
source = file or cam

if source:
    img = np.array(Image.open(source).convert("RGB"))
    result = model(img[..., ::-1])[0]
    st.image(result.plot()[..., ::-1], caption="Detections")
