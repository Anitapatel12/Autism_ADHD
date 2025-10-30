from sklearn.datasets import load_files       
from keras.utils import to_categorical
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tqdm import tqdm
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D
from tensorflow.keras.layers import Dropout, Flatten, Dense, Activation
from tensorflow.keras.models import Sequential
from tensorflow.keras import optimizers
from tensorflow.keras import callbacks
from PIL import ImageFile
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score, recall_score, roc_curve
import seaborn as sns

ImageFile.LOAD_TRUNCATED_IMAGES = True

tar = 2
path = './dataset/'

# Function to load train, test, and validation datasets
def load_data(path):
    data = load_files(path)
    files = np.array(data['filenames'])
    targets = to_categorical(np.array(data['target']), tar)
    return files, targets

# Load datasets
train_files, train_targets = load_data(path)
train_files, test_files, train_targets, test_targets = train_test_split(
    train_files, train_targets, test_size=0.2, random_state=42)

# Preprocessing function
def path_to_tensor(img_path, width=224, height=224):
    img = image.load_img(img_path, target_size=(width, height))
    x = image.img_to_array(img)
    return np.expand_dims(x, axis=0)

def paths_to_tensor(img_paths, width=224, height=224):
    list_of_tensors = [path_to_tensor(img_path, width, height) for img_path in tqdm(img_paths)]
    return np.vstack(list_of_tensors)

# Pre-process the data
train_tensors = paths_to_tensor(train_files).astype('float32') / 255
test_tensors = paths_to_tensor(test_files).astype('float32') / 255

# Model parameters
img_width, img_height = 224, 224
batch_size = 32
epochs = 50
nb_filters1 = 32
nb_filters2 = 64
conv1_size = 3
conv2_size = 3
pool_size = 3
lr = 0.0004

# CNN Model
model = Sequential()
model.add(Conv2D(nb_filters1, (conv1_size, conv1_size), padding='same', input_shape=(img_width, img_height, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(pool_size, pool_size)))

model.add(Conv2D(nb_filters2, (conv2_size, conv2_size), padding='same'))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(pool_size, pool_size)))

model.add(Flatten())
model.add(Dense(256))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(tar, activation='softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer=optimizers.RMSprop(learning_rate=lr),
              metrics=['accuracy'])

# Train model
hist = model.fit(train_tensors, train_targets, validation_split=0.3, epochs=epochs, batch_size=batch_size)

# Function to graph the history
def show_history_graph(history):
    plt.figure(figsize=(12, 5))
    
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')

    plt.show()

show_history_graph(hist)

# Evaluate model
test_loss, test_acc = model.evaluate(test_tensors, test_targets)
y_pred = model.predict(test_tensors)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(test_targets, axis=1)

# Compute metrics
accuracycnn = accuracy_score(y_true_classes, y_pred_classes)
precisioncnn = precision_score(y_true_classes, y_pred_classes, average='weighted')
f1scorecnn = f1_score(y_true_classes, y_pred_classes, average='weighted')
recallscorecnn = recall_score(y_true_classes, y_pred_classes, average='weighted')

print(f'Accuracy: {accuracycnn * 100:.2f}%')
print(f'Precision: {precisioncnn:.2f}')
print(f'F1-score: {f1scorecnn:.2f}')
print(f'Recall-score: {recallscorecnn:.2f}')

# Compute ROC curve
fpr, tpr, _ = roc_curve(y_true_classes >= 1, y_pred_classes >= 1)
plt.figure(figsize=(8, 8))
plt.title('Receiver Operating Characteristic')
plt.plot(fpr, tpr, label='ROC Curve')
plt.legend(loc='lower right')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([-0.1, 1.1])
plt.ylim([-0.1, 1.1])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=range(tar), yticklabels=range(tar))
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Save model
model.save('trained_model_DNN1.h5')
print('Model saved')

