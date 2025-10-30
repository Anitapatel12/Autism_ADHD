from tensorflow.keras.models import load_model

# Replace with the correct model path
model_path = "adhd_model_finetuned.h5"

print(f"Loading model: {model_path}")

try:
    model = load_model(model_path)
    print("Model loaded successfully!\n")
    
    print("---- Model Summary ----")
    model.summary()

    print("\nModel Inputs:", model.inputs)
    print("Model Outputs:", model.outputs)

except Exception as e:
    print("Error loading model:", e)
