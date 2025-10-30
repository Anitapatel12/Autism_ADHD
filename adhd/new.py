import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tkinter import filedialog, Tk

# Parameters
img_width, img_height = 224, 224
class_names = ["No ADHD", "ADHD"]  # ✅ Updated labels

# Load the trained model
model = load_model("trained_model_DNN1.h5")
print("✅ Model loaded successfully!")

# Function to predict image
def predict_image(img_path):
    try:
        # Load and preprocess image
        img = image.load_img(img_path, target_size=(img_width, img_height))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = x.astype("float32") / 255.0

        # Prediction
        preds = model.predict(x)
        predicted_class = np.argmax(preds, axis=1)[0]
        confidence = np.max(preds)

        # Show result
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Prediction: {class_names[predicted_class]} (Confidence: {confidence:.2f})")
        plt.show()

        return predicted_class, confidence

    except Exception as e:
        print(f"⚠️ Error: {e}")

# ======================
# Continuous image selection
# ======================
root = Tk()
root.withdraw()  # Hide Tkinter window

while True:
    file_path = filedialog.askopenfilename(
        initialdir=r"C:\Users\venka\Desktop\ADHD\Dataset",
        title="Select an Image (Cancel to Exit)",
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )

    if file_path:
        print(f"📂 Selected: {file_path}")
        predict_image(file_path)
    else:
        print("❌ No file selected. Exiting...")
        break
