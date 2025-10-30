import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from collections import deque

# Parameters
img_width, img_height = 224, 224
class_names = ["No ADHD", "ADHD"]  # Change to your classes

# Load trained model
model = load_model("trained_model_adhd_DNN1.h5")

# Prediction smoothing
prediction_window = deque(maxlen=15)  # Last 15 frames

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to RGB & resize
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_width, img_height))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    preds = model.predict(img_array, verbose=0)
    pred_class = np.argmax(preds, axis=1)[0]
    confidence = np.max(preds)

    # Add to rolling window
    prediction_window.append(pred_class)
    smooth_class = max(set(prediction_window), key=prediction_window.count)

    # Display result
    label = f"{class_names[smooth_class]} ({confidence*100:.1f}%)"
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Real-Time ADHD Detection", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()





##import cv2
##import numpy as np
##from tensorflow.keras.models import load_model
##
### Parameters
##img_width, img_height = 224, 224
##class_names = ["ADHD", "NO ADHD"]
##emotion_classes = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
##
### Load trained models
##model = load_model("trained_model_DNN1.h5")
##emotion_model = load_model("emotion_model.h5")
##
### Haar cascades
##face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
##eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
##
##def eye_status(eye_w, eye_h):
##    return "Closed" if eye_h < 12 else "Open"
##
##def preprocess_image(frame):
##    img = cv2.resize(frame, (img_width, img_height))
##    img = img.astype("float32") / 255.0
##    return np.expand_dims(img, axis=0)
##
### Start webcam
##cap = cv2.VideoCapture(0)
##
##while True:
##    ret, frame = cap.read()
##    if not ret:
##        break
##
##    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
##    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
##
##    for (x, y, w, h) in faces:
##        roi_color = frame[y:y+h, x:x+w]
##        roi_gray = gray[y:y+h, x:x+w]
##
##        # Autism Prediction
##        preds = model.predict(preprocess_image(roi_color), verbose=0)
##        predicted_class = np.argmax(preds)
##        confidence = np.max(preds)
##        label = f"{class_names[predicted_class]} ({confidence:.2f})"
##        color = (0, 255, 0) if predicted_class == 1 else (0, 0, 255)
##
##        # Emotion Prediction
##        try:
##            face_gray = cv2.resize(roi_gray, (48, 48))
##            face_gray = face_gray.astype("float32") / 255.0
##            face_gray = np.expand_dims(face_gray, axis=(0, -1))
##            emotion_preds = emotion_model.predict(face_gray, verbose=0)
##            emotion_idx = np.argmax(emotion_preds)
##            emotion_label = emotion_classes[emotion_idx]
##            emotion_conf = np.max(emotion_preds)
##            emotion_text = f"Emotion: {emotion_label} ({emotion_conf:.2f})"
##        except:
##            emotion_text = "Emotion: Unknown"
##
##        # Draw face box & labels
##        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
##        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
##        cv2.putText(frame, emotion_text, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
##
##        # Eye Detection
##        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(15, 15))
##        for (ex, ey, ew, eh) in eyes[:2]:
##            status = eye_status(ew, eh)
##            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
##            cv2.putText(roi_color, f"Eye: {status}", (ex, ey-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
##
##    cv2.imshow("Autism & Emotion Detection", frame)
##
##    if cv2.waitKey(1) & 0xFF == ord('q'):
##        break
##
##cap.release()
##cv2.destroyAllWindows()
##
