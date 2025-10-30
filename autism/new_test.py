import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque

# ===========================
# PARAMETERS
# ===========================
MODEL_PATH = 'autism_model_finetuned.h5'
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.5      # Minimum confidence for face detection
ROLLING_FRAMES = 10       # Number of frames for smoothing prediction
MIN_FACE_SIZE = 50        # Skip small faces

# ===========================
# LOAD TRAINED MODEL
# ===========================
model = load_model(MODEL_PATH)

# ===========================
# DNN FACE DETECTOR
# ===========================
face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# ===========================
# VIDEO CAPTURE
# ===========================
cap = cv2.VideoCapture(0)
pred_queue = deque(maxlen=ROLLING_FRAMES)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    
    # Prepare blob for DNN face detector
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0), swapRB=False, crop=False)
    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < CONF_THRESHOLD:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype("int")
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Skip tiny faces
        if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
            continue

        # Extract face ROI
        face_img = frame[y1:y2, x1:x2]
        if face_img.size == 0:
            continue

        # Preprocess face for MobileNetV2
        face_resized = cv2.resize(face_img, IMG_SIZE)
        face_array = np.expand_dims(face_resized, axis=0)
        face_array = preprocess_input(face_array)

        # Predict Autism / No Autism
        pred = model.predict(face_array)[0][0]  # 0=No Autism, 1=Autism
        pred_queue.append(pred)
        avg_pred = np.mean(pred_queue)

        label = "Autism" if avg_pred > 0.5 else "No Autism"
        color = (0, 0, 255) if label == "Autism" else (0, 255, 0)

        # Draw rectangle and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} ({avg_pred:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Display the frame
    cv2.imshow("Autism Detection", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
