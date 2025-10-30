import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing import image

# ===========================
# PARAMETERS
# ===========================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_INITIAL = 10
EPOCHS_FINETUNE = 10
LEARNING_RATE_INITIAL = 1e-4
LEARNING_RATE_FINETUNE = 1e-5

# ===========================
# DATASET PATHS
# ===========================
train_dir = "dataset/train"
val_dir = "dataset/val"

# ===========================
# DATA AUGMENTATION + PREPROCESSING
# ===========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# ===========================
# BASE MODEL - MOBILENETV2
# ===========================
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers for initial training

# ===========================
# CUSTOM CLASSIFIER
# ===========================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  # Binary classification
])

# ===========================
# COMPILE & CALLBACKS
# ===========================
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE_INITIAL),
              loss='binary_crossentropy',
              metrics=['accuracy'])

checkpoint = ModelCheckpoint('autism_model_initial.h5', monitor='val_accuracy', save_best_only=True, mode='max')
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

# ===========================
# INITIAL TRAINING
# ===========================
print("\n=== Initial Training (Frozen Base) ===\n")
model.fit(train_generator,
          validation_data=val_generator,
          epochs=EPOCHS_INITIAL,
          callbacks=[checkpoint, early_stop])

# ===========================
# FINE-TUNING (UNFREEZE TOP LAYERS)
# ===========================
print("\n=== Fine-Tuning (Unfreezing Top Layers) ===\n")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False  # Keep lower layers frozen

model.compile(optimizer=Adam(learning_rate=LEARNING_RATE_FINETUNE),
              loss='binary_crossentropy',
              metrics=['accuracy'])

checkpoint_fine = ModelCheckpoint('autism_model_finetuned.h5', monitor='val_accuracy', save_best_only=True, mode='max')

model.fit(train_generator,
          validation_data=val_generator,
          epochs=EPOCHS_FINETUNE,
          callbacks=[checkpoint_fine, early_stop])

print("\nTraining complete. Model saved as 'autism_model_finetuned.h5'\n")
