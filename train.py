import numpy as np
import os
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

# Load dataset
data_dir = "data/train"

data = []
emotions = []

for emotion in os.listdir(data_dir):
    emotion_path = os.path.join(data_dir, emotion)

    if not os.path.isdir(emotion_path):
        continue

    for file in os.listdir(emotion_path):
        file_path = os.path.join(emotion_path, file)

        img = cv2.imread(file_path)

        # Skip unreadable images
        if img is None:
            continue

        # Resize to 224x224 (IMPORTANT for ResNet)
        img = cv2.resize(img, (224, 224))

        # Convert BGR → RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Preprocess for ResNet
        img = preprocess_input(img)

        data.append(img)
        emotions.append(emotion)

data = np.array(data)

# Manual mapping
emotion_map = {
    "angry": 0,
    "disgusted": 1,
    "fearful": 2,
    "happy": 3,
    "sad": 4,
    "surprised": 5,
    "neutral": 6
}

labels = [emotion_map[e] for e in emotions]
labels = to_categorical(labels)

# Stratified split (IMPORTANT)
emotion_indices = [emotion_map[e] for e in emotions]

X_train, X_test, y_train, y_test = train_test_split(
    data, labels,
    test_size=0.2,
    random_state=42,
    stratify=emotion_indices
)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

datagen.fit(X_train)

# Load ResNet50
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base layers
base_model.trainable = False

# Fine-tune last layers
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Build model
x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(7, activation="softmax")(x)

model = keras.Model(inputs=base_model.input, outputs=output)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    validation_data=(X_test, y_test),
    epochs=50,
    callbacks=[early_stopping]
)

# Save model
model.save("model/emotion_detection_model.h5")

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)