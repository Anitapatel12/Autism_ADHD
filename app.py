from flask import Flask, render_template, request, redirect, url_for, flash, session, Response
import sqlite3, os, cv2
import numpy as np
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.security import generate_password_hash, check_password_hash
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt

# -----------------------
# Flask + Config
# -----------------------
app = Flask(__name__)
app.secret_key = "replace_this_with_a_random_secret"
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DB_PATH = "users.db"

# -----------------------
# Database helpers
# -----------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS users (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            name TEXT NOT NULL,
                            email TEXT UNIQUE NOT NULL,
                            password TEXT NOT NULL
                          )''')
        conn.commit()

def get_db_connection():
    return sqlite3.connect(DB_PATH)

# -----------------------
# Models (load once)
# -----------------------
# adjust paths as needed
adhd_model = load_model("adhd/trained_model_DNN1.h5")
autism_model = load_model("autism/trained_model_DNN1.h5")
emotion_model = load_model("emotion_model.h5")

adhd_classes = ["No ADHD", "ADHD"]
autism_classes = ["No autism", "Autism"]
emotion_classes = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# -----------------------
# Haar cascades
# -----------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

def eye_status(eye_w, eye_h):
    return "Closed" if eye_h < 12 else "Open"

# -----------------------
# Existing static prediction function
# (kept as-is, minor path fix for result write)
# -----------------------
def run_prediction(model, class_names, img_path):
    try:
        img_width, img_height = 224, 224

        # ADHD/Autism prediction
        img = image.load_img(img_path, target_size=(img_width, img_height))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = x.astype("float32") / 255.0
        preds = model.predict(x, verbose=0)
        predicted_class = np.argmax(preds, axis=1)[0]
        confidence = float(np.max(preds))
        prediction_label = class_names[predicted_class]

        # Load original image
        orig_img = cv2.imread(img_path)
        if orig_img is None:
            return "Error reading image", 0.0, "Unknown", 0.0, None

        gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))

        emotion_label, emotion_conf = "Unknown", 0.0

        for (x_f, y_f, w_f, h_f) in faces:
            roi_gray = gray[y_f:y_f + h_f, x_f:x_f + w_f]
            roi_color = orig_img[y_f:y_f + h_f, x_f:x_f + w_f]

            # Emotion Prediction
            try:
                face_gray = cv2.resize(roi_gray, (48, 48))
                face_gray = face_gray.astype("float32") / 255.0
                face_gray = np.expand_dims(face_gray, axis=(0, -1))
                emotion_preds = emotion_model.predict(face_gray, verbose=0)
                emotion_idx = np.argmax(emotion_preds)
                emotion_label = emotion_classes[emotion_idx]
                emotion_conf = float(np.max(emotion_preds))
                cv2.putText(orig_img, f"Emotion: {emotion_label} ({emotion_conf:.2f})",
                            (x_f, y_f + h_f + 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)
            except Exception:
                pass

            # Eyes Detection
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=2, minSize=(10, 10))
            for (ex, ey, ew, eh) in eyes[:2]:
                status = eye_status(ew, eh)
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
                cv2.putText(roi_color, f"{status}", (ex, ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # ADHD/Autism Label
            cv2.putText(orig_img,
                        f"{prediction_label} ({confidence:.2f})",
                        (x_f, y_f - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255) if prediction_label.lower() in ["adhd", "autism"] else (0, 255, 0), 2)

        # Save result image
        result_path = os.path.join(UPLOAD_FOLDER, "result.jpg")
        cv2.imwrite(result_path, orig_img)
        return prediction_label, confidence, emotion_label, emotion_conf, result_path
    except Exception as e:
        print(f"Error: {e}")
        return "Error", 0.0, "Unknown", 0.0, None

# -----------------------
# Routes (index + user auth + static prediction)
# -----------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                               (name, email, password))
                conn.commit()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Email already registered!", "danger")
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    error_message = None
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        conn = get_db_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = cursor.fetchone()
        conn.close()
        if user and check_password_hash(user['password'], password):
            session['logged_in'] = True
            session['email'] = email
            return redirect(url_for('index'))
        else:
            error_message = "Invalid credentials, please try again!"
    return render_template('login.html', error_message=error_message)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    session.pop('email', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/adhd', methods=['GET', 'POST'])
def adhd_predict():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            path = os.path.join(UPLOAD_FOLDER, secure_filename(file.filename))
            file.save(path)
            label, conf, emotion, emo_conf, img_path = run_prediction(adhd_model, adhd_classes, path)
            return render_template('result.html', label=label, conf=conf, emotion=emotion,
                                   emo_conf=emo_conf, img_path=img_path)
    return render_template('adhd.html')

@app.route('/autism', methods=['GET', 'POST'])
def autism_predict():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            path = os.path.join(UPLOAD_FOLDER, secure_filename(file.filename))
            file.save(path)
            label, conf, emotion, emo_conf, img_path = run_prediction(autism_model, autism_classes, path)
            return render_template('result.html', label=label, conf=conf, emotion=emotion,
                                   emo_conf=emo_conf, img_path=img_path)
    return render_template('autism.html')

# -----------------------
# Real-time streaming helpers
# -----------------------
def preprocess_frame_for_model(frame, target_size=(224, 224)):
    img = cv2.resize(frame, target_size)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)
def generate_frames_for_model(pick_model_name):
    """
    Real-time ADHD/Autism prediction using finetuned models
    with emotion detection and eye detection overlays.
    """
    # Choose model + labels
    if pick_model_name == 'adhd':
        model_path = "adhd/adhd_model_finetuned.h5"
        class_names = ["No ADHD", "ADHD"]
        threshold_logic = True  # Apply >63% rule
    else:
        model_path = "autism/autism_model_finetuned.h5"
        class_names = ["No autism", "Autism"]
        threshold_logic = True  # Apply same logic if needed

    model = load_model(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot access webcam")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                roi_color = frame[y:y+h, x:x+w]
                roi_gray = gray[y:y+h, x:x+w]

                # Preprocess face
                face = cv2.resize(roi_color, (224, 224))
                face = face.astype("float32") / 255.0
                face = np.expand_dims(face, axis=0)

                # Prediction
                try:
                    prediction = model.predict(face, verbose=0)[0]
                    class_index = int(np.argmax(prediction))
                    conf_percent = float(prediction[class_index] * 100)

                    label = f"{class_names[class_index]} ({conf_percent:.2f}%)"
                    color = (0, 255, 0) if class_index == 0 else (0, 0, 255)

                    # Apply threshold logic (e.g., ADHD >63%)
                    if threshold_logic and class_index == 0 and conf_percent > 63:
                        label = f"{class_names[1]} ({conf_percent:.2f}%)"
                        color = (0, 0, 255)

                except Exception as e:
                    label = "Prediction Error"
                    color = (0, 255, 255)

                # Emotion Prediction
                try:
                    face_gray = cv2.resize(roi_gray, (48, 48))
                    face_gray = face_gray.astype("float32") / 255.0
                    face_gray = np.expand_dims(face_gray, axis=(0, -1))
                    emotion_preds = emotion_model.predict(face_gray, verbose=0)
                    emotion_idx = int(np.argmax(emotion_preds))
                    emotion_label = emotion_classes[emotion_idx]
                    emotion_conf = float(np.max(emotion_preds))
                    emotion_text = f"{emotion_label} ({emotion_conf:.2f})"
                except Exception:
                    emotion_text = "Unknown"

                # Eye detection
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(15, 15))
                for (ex, ey, ew, eh) in eyes[:2]:
                    status = eye_status(ew, eh)
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                    cv2.putText(roi_color, f"{status}", (ex, ey-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

                # Draw face rectangle + label + emotion
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"Emotion: {emotion_text}", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        cap.release()


# -----------------------
# Streaming endpoints
# -----------------------
@app.route('/adhd_realtime')
def adhd_realtime_page():
    return render_template('adhd_realtime.html')

@app.route('/autism_realtime')
def autism_realtime_page():
    return render_template('autism_realtime.html')

@app.route('/video_feed_adhd')
def video_feed_adhd():
    return Response(generate_frames_for_model('adhd'),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed_autism')
def video_feed_autism():
    return Response(generate_frames_for_model('autism'),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# -----------------------
# Run app
# -----------------------
if __name__ == '__main__':
    init_db()
    print("Starting Flask with realtime ADHD & Autism streams.")
    app.run(host='0.0.0.0', debug=True, threaded=True)
