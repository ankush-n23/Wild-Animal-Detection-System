import streamlit as st
import cv2
import tempfile
import numpy as np
from ultralytics import YOLO
import math
import os

# Load YOLO model (replace 'best.pt' with your actual model path)
model = YOLO('best.pt')

classnames = [
    'antelope', 'bear', 'cheetah', 'human', 'coyote', 'crocodile', 'deer', 'elephant', 'flamingo',
    'fox', 'giraffe', 'gorilla', 'hedgehog', 'hippopotamus', 'hornbill', 'horse', 'hummingbird', 'hyena',
    'kangaroo', 'koala', 'leopard', 'lion', 'meerkat', 'mole', 'monkey', 'moose', 'okapi', 'orangutan',
    'ostrich', 'otter', 'panda', 'pelecaniformes', 'porcupine', 'raccoon', 'reindeer', 'rhino', 'rhinoceros',
    'snake', 'squirrel', 'swan', 'tiger', 'turkey', 'wolf', 'woodpecker', 'zebra'
]
wild_animals = set(classnames)  # Set of all wild animals for detection

# Set page configuration
st.set_page_config(
    page_title="Wild Animal Detection",
    page_icon="🐾",
    layout="wide"
)

# Page Title
st.title("🐾 Wild Animal Detection System")
st.markdown(
    """
    **Detect wild animals in images and videos using YOLO model.**
    Upload your file and let the system identify any wild animals present. Stay aware and informed!
    """
)

# Custom CSS Styling
st.markdown("""
    <style>
        .stApp {
            background-color: #f4f7f6;
        }
        .sidebar .sidebar-content {
            background-color: #2a2a2a;
            color: white;
        }
        .stButton>button {
            background-color: #2a9d8f;
            color: white;
        }
        .stFileUploader>div {
            background-color: #264653;
            color: white;
            padding: 10px;
        }
        .stProgress>div>div {
            background-color: #e76f51;
        }
        .stMarkdown {
            color: #264653;
        }
        .alert-warning {
            background-color: #f4a261;
            color: #e76f51;
            padding: 10px;
            border-radius: 5px;
            margin: 5px 0;
        }
        .alert-success {
            background-color: #a8dadc;
            color: #457b9d;
            padding: 10px;
            border-radius: 5px;
            margin: 5px 0;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar Options
st.sidebar.header("⚙️ Options")
tab_option = st.sidebar.radio("Choose an action:", ("Image Upload", "Video Upload"))

# Image Upload Section
if tab_option == "Image Upload":
    st.sidebar.subheader("📸 Image Upload")
    uploaded_file = st.sidebar.file_uploader("Upload an image file", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        st.info("Processing your image...")
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        frame = cv2.resize(image, (640, 480))

        # Model prediction
        result = model(frame, stream=True)
        wild_animal_detected = False

        for info in result:
            boxes = info.boxes
            for box in boxes:
                confidence = box.conf[0]
                confidence = math.ceil(confidence * 100)
                class_index = int(box.cls[0])

                if confidence > 50 and classnames[class_index] in wild_animals:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f'{classnames[class_index]} {confidence}%', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    wild_animal_detected = True

        st.image(frame, channels="BGR", caption="Processed Image")
        if wild_animal_detected:
            st.markdown('<div class="alert-warning">⚠️ Warning: Wild Animal Detected!</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-success">✅ No Wild Animals Detected.</div>', unsafe_allow_html=True)

# Video Upload Section
if tab_option == "Video Upload":
    st.sidebar.subheader("🎥 Video Upload")
    uploaded_file = st.sidebar.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_file:
        st.info("Processing your video. Please wait...")
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        vid_cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        progress_bar = st.progress(0)
        frame_count = int(vid_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current_frame = 0

        while vid_cap.isOpened():
            ret, frame = vid_cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            result = model(frame, stream=True)

            wild_animal_detected = False
            for info in result:
                boxes = info.boxes
                for box in boxes:
                    confidence = box.conf[0]
                    confidence = math.ceil(confidence * 100)
                    class_index = int(box.cls[0])

                    if confidence > 50 and classnames[class_index] in wild_animals:
                        x1, y1, x2, y2 = box.xyxy[0]
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, f'{classnames[class_index]} {confidence}%', (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        wild_animal_detected = True

            stframe.image(frame, channels="BGR")
            current_frame += 1
            progress_bar.progress(current_frame / frame_count)

            if wild_animal_detected:
                st.markdown(f'<div class="alert-warning">⚠️ Wild Animal Detected in Frame {current_frame}!</div>', unsafe_allow_html=True)

        vid_cap.release()
        st.success("Video processing complete!")
