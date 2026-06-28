import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
from playsound import playsound

model = load_model("drowsiness_model.h5")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

SEQUENCE_LENGTH = 10
sequence = deque(maxlen=SEQUENCE_LENGTH)

cap = cv2.VideoCapture(0)

print("Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (64,64))
        face = face / 255.0

        sequence.append(face)

        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

        if len(sequence) == SEQUENCE_LENGTH:
            seq = np.array(sequence)
            seq = np.expand_dims(seq, axis=0)

            prediction = model.predict(seq, verbose=0)
            prob = prediction[0][1]

            if prob > 0.6:
                cv2.putText(frame,"DROWSY ALERT!",(50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)
                try:
                    playsound("alarm.mp3", block=False)
                except:
                    pass
            else:
                cv2.putText(frame,"AWAKE",(50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.putText(frame,f"Prob: {prob:.2f}",(50,100),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()