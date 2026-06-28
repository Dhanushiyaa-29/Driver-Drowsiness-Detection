import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
from PIL import Image

# Load Model
model = load_model("drowsiness_model.h5")

# Face Detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# UI
st.title("🚗 Driver Drowsiness Detection")
option = st.radio("Choose Mode:", ["Image Upload", "Live Webcam"])

# IMAGE MODE
if option == "Image Upload":

    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        img = np.array(image)
        img = cv2.resize(img, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0

        seq = np.array([img] * 10)
        seq = np.expand_dims(seq, axis=0)

        prediction = model.predict(seq)
        label = np.argmax(prediction)

        if label == 0:
            st.success("AWAKE ✅")
        else:
            st.error("DROWSY ⚠️")


# WEBCAM MODE
if option == "Live Webcam":

    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

    sequence = deque(maxlen=10)
    pred_history = deque(maxlen=3)   # smoothing
    drowsy_counter = 0               # delay control

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.write("Camera not working")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        face_img = np.zeros((64, 64, 3))

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (64, 64))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = face / 255.0

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            face_img = face
            break

        sequence.append(face_img)

        if len(sequence) == 10:
            seq = np.array(sequence)
            seq = np.expand_dims(seq, axis=0)

            prediction = model.predict(seq, verbose=0)
            prob = prediction[0][1]   # drowsy probability

            # ✅ balanced threshold
            current_label = 1 if prob > 0.5 else 0

            # ✅ smoothing
            pred_history.append(current_label)
            label = max(set(pred_history), key=pred_history.count)

            # ✅ delay control
            if label == 1:
                drowsy_counter += 1
            else:
                drowsy_counter = 0

            # ✅ final decision
            if drowsy_counter >= 2:
                text = "DROWSY ALERT!"
                color = (0, 0, 255)
            else:
                text = "AWAKE"
                color = (0, 255, 0)

            # ✅ show probability (for debugging)
            cv2.putText(frame, f"Prob: {prob:.2f}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, text, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()