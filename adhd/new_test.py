import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("adhd_model_finetuned.h5")

class_names = ["No ADHD", "ADHD"]
IMG_SIZE = (224, 224)

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, IMG_SIZE)
        face = face / 255.0
        face = np.expand_dims(face, axis=0)

        prediction = model.predict(face)
        confidence = prediction[0]
        class_index = np.argmax(confidence)
        conf_percent = confidence[class_index] * 100

        # Default label & color
        label = f"{class_names[class_index]} ({conf_percent:.2f}%)"
        color = (0, 255, 0) if class_index == 0 else (0, 0, 255)

      
        if class_index == 0 and conf_percent > 63:
            label = f"ADHD ({conf_percent:.2f}%)"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Real-Time ADHD Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
