import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime, time

# ==========================================
# TIME RESTRICTION
# TEMPORARY TESTING: AVAILABLE ALL DAY
# ==========================================

current_time = datetime.now().time()

# Temporary for testing tonight
start_time = time(0, 0)
end_time = time(23, 59)

if not (start_time <= current_time <= end_time):
    print("Sign Language Detection is available only from 6 PM to 10 PM.")
    exit()

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading Sign Language Model...")

model = tf.keras.models.load_model("model/sign_model.h5")

classes = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "L"
]

print("Model Loaded Successfully!")
print("Classes:", classes)

# ==========================================
# OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

print("Webcam Started!")
print("Place your hand inside the green box.")
print("Press Q to quit.")

# ==========================================
# REAL-TIME DETECTION
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Prediction box
    box_size = 300

    x1 = (width - box_size) // 2
    y1 = (height - box_size) // 2

    x2 = x1 + box_size
    y2 = y1 + box_size

    # Extract region
    roi = frame[y1:y2, x1:x2]

    # Resize
    img = cv2.resize(roi, (64, 64))

    # Normalize
    img = img.astype("float32") / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)

    predicted_index = np.argmax(prediction)

    confidence = prediction[0][predicted_index] * 100

    predicted_sign = classes[predicted_index]

    # ==========================================
    # DRAW BOX
    # ==========================================

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # ==========================================
    # DISPLAY RESULT
    # ==========================================

    result_text = (
        f"Sign: {predicted_sign} | "
        f"Confidence: {confidence:.1f}%"
    )

    cv2.putText(
        frame,
        result_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Place hand inside box",
        (30, height - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to quit",
        (30, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Show window
    cv2.imshow(
        "Sign Language Detection",
        frame
    )

    # Quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# CLOSE
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Webcam stopped.")