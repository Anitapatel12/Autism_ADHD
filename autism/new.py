import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tkinter import filedialog, Tk
import cv2

# ======================
# Parameters
# ======================
img_width, img_height = 224, 224
class_names = ["No autism", "Autism"]
emotion_classes = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Load trained models
model = load_model("trained_model_DNN1.h5")   # Autism model
emotion_model = load_model("emotion_model.h5")  # Emotion model
print("✅ Models loaded successfully!")

# Haar cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# ======================
# Helper: Eye status
# ======================
def eye_status(eye_w, eye_h):
    if eye_h < 12:  # heuristic
        return "Closed"
    else:
        return "Open"

# ======================
# Prediction function
# ======================
def predict_image(img_path):
    try:
        # Preprocess for autism model
        img = image.load_img(img_path, target_size=(img_width, img_height))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = x.astype("float32") / 255.0

        # Autism Prediction
        preds = model.predict(x, verbose=0)
        predicted_class = np.argmax(preds, axis=1)[0]
        confidence = np.max(preds)
        prediction_label = class_names[predicted_class]

        # Load original image
        orig_img = cv2.imread(img_path)
        gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)

        # Detect face
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
        )

        if len(faces) == 0:
            print("⚠️ No face detected.")
        else:
            for (x_f, y_f, w_f, h_f) in faces:
                cv2.rectangle(orig_img, (x_f, y_f), (x_f + w_f, y_f + h_f), (255, 0, 0), 2)

                roi_gray = gray[y_f:y_f + h_f, x_f:x_f + w_f]
                roi_color = orig_img[y_f:y_f + h_f, x_f:x_f + w_f]

                # ======================
                # Emotion Prediction
                # ======================
                face_gray = cv2.resize(roi_gray, (48, 48))
                face_gray = face_gray.astype("float32") / 255.0
                face_gray = np.expand_dims(face_gray, axis=0)
                face_gray = np.expand_dims(face_gray, axis=-1)

                emotion_preds = emotion_model.predict(face_gray, verbose=0)
                emotion_idx = np.argmax(emotion_preds)
                emotion_label = emotion_classes[emotion_idx]
                emotion_conf = np.max(emotion_preds)

                cv2.putText(orig_img,
                            f"Emotion: {emotion_label} ({emotion_conf:.2f})",
                            (x_f, y_f + h_f + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)

                # ======================
                # Eye Detection
                # ======================
                eyes = eye_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.1, minNeighbors=6, minSize=(20, 20)
                )
                valid_eyes = []
                for (ex, ey, ew, eh) in eyes:
                    if ey + eh < h_f // 2 and ew < w_f * 0.6:
                        valid_eyes.append((ex, ey, ew, eh))

                if len(valid_eyes) > 2:
                    valid_eyes.sort(key=lambda e: e[2] * e[3], reverse=True)
                    valid_eyes = valid_eyes[:2]

                if len(valid_eyes) == 0:
                    cv2.putText(roi_color, "Eyes not detected", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                else:
                    for (ex, ey, ew, eh) in valid_eyes:
                        status = eye_status(ew, eh)
                        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
                        cv2.putText(roi_color, f"Eye: {status}", (ex, ey - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Autism/No Autism label
                cv2.putText(orig_img,
                            f"{prediction_label} ({confidence:.2f})",
                            (x_f, y_f - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255) if prediction_label == "Autism" else (0, 255, 0),
                            2)

        # Show
        img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        plt.imshow(img_rgb)
        plt.axis("off")
        plt.title(f"Prediction: {prediction_label} (Confidence: {confidence:.2f})")
        plt.show()

        return predicted_class, confidence, emotion_label, emotion_conf

    except Exception as e:
        print(f"⚠️ Error: {e}")


# ======================
# Continuous image selection
# ======================
root = Tk()
root.withdraw()

while True:
    file_path = filedialog.askopenfilename(
        initialdir=r"C:\\Users\\venka\\Desktop\\ADHD\\autism\\Dataset",
        title="Select an Image (Cancel to Exit)",
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )

    if file_path:
        print(f"📂 Selected: {file_path}")
        predict_image(file_path)
    else:
        print("👋 No file selected. Exiting...")
        break
