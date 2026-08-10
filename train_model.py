import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("Starting Sign Language Model Training...")

# Dataset path
dataset_path = "dataset/asl_alphabet_train"

# Classes we want to recognize
selected_classes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "L"]

IMG_SIZE = 64
BATCH_SIZE = 32

# Data preparation
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

# Training data
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    classes=selected_classes,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    subset="training",
    shuffle=True
)

# Validation data
validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    classes=selected_classes,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    subset="validation",
    shuffle=False
)

print("Classes:", train_data.class_indices)
print("Training images:", train_data.samples)
print("Validation images:", validation_data.samples)

# CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation="relu",
           input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.5),

    Dense(len(selected_classes), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

print("Training started...")

model.fit(
    train_data,
    validation_data=validation_data,
    epochs=5
)

# Create model folder
os.makedirs("model", exist_ok=True)

# Save model
model.save("model/sign_model.h5")

# Save class names
with open("model/classes.txt", "w") as file:
    for class_name in selected_classes:
        file.write(class_name + "\n")

print("=================================")
print("Training Completed Successfully!")
print("Model saved: model/sign_model.h5")
print("Classes saved: model/classes.txt")
print("=================================")