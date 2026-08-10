import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime, time

print("GUI PROGRAM STARTED")

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading Sign Language Model...")

model = tf.keras.models.load_model("model/sign_model.h5")

classes = [
    "A", "B", "C", "D", "E",
    "F", "G", "H", "I", "L"
]

print("Model Loaded Successfully!")

# ==========================================
# TIME CHECK
# TEMPORARY TESTING MODE
# ==========================================

def check_time():

    current_time = datetime.now().time()

    # Temporary testing
    start_time = time(18, 0)
    end_time = time(22, 0)

    return start_time <= current_time <= end_time


# ==========================================
# IMAGE PREDICTION
# ==========================================

def predict_image(image):

    image = image.resize((64, 64))

    image_array = np.array(image)

    image_array = image_array.astype("float32") / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(
        image_array,
        verbose=0
    )

    index = np.argmax(prediction)

    confidence = prediction[0][index] * 100

    sign = classes[index]

    return sign, confidence


# ==========================================
# UPLOAD IMAGE
# ==========================================

def upload_image():

    if not check_time():

        messagebox.showwarning(
            "Unavailable",
            "Sign Language Detection is available only from 6 PM to 10 PM."
        )

        return

    file_path = filedialog.askopenfilename(
        title="Select Sign Language Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    try:

        image = Image.open(file_path).convert("RGB")

        sign, confidence = predict_image(image)

        display_image = image.copy()

        display_image.thumbnail((450, 350))

        photo = ImageTk.PhotoImage(display_image)

        image_label.config(
            image=photo
        )

        image_label.image = photo

        result_label.config(
            text=f"Predicted Sign: {sign}\nConfidence: {confidence:.1f}%"
        )

    except Exception as e:

        messagebox.showerror(
            "Error",
            f"Could not process image:\n{e}"
        )


# ==========================================
# WEBCAM
# ==========================================

camera = None
camera_running = False


def start_camera():

    global camera
    global camera_running

    if not check_time():

        messagebox.showwarning(
            "Unavailable",
            "Sign Language Detection is available only from 6 PM to 10 PM."
        )

        return

    if camera_running:
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        messagebox.showerror(
            "Camera Error",
            "Could not open webcam."
        )

        return

    camera_running = True

    update_camera()


def update_camera():

    global camera_running

    if not camera_running:
        return

    ret, frame = camera.read()

    if not ret:

        stop_camera()

        return

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Center prediction box
    box_size = 300

    x1 = (width - box_size) // 2
    y1 = (height - box_size) // 2

    x2 = x1 + box_size
    y2 = y1 + box_size

    roi = frame[y1:y2, x1:x2]

    image = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (64, 64)
    )

    image = image.astype("float32") / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    prediction = model.predict(
        image,
        verbose=0
    )

    index = np.argmax(prediction)

    confidence = prediction[0][index] * 100

    sign = classes[index]

    # Draw box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Sign: {sign}  {confidence:.1f}%",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    frame = Image.fromarray(frame)

    frame = ImageTk.PhotoImage(frame)

    video_label.config(
        image=frame
    )

    video_label.image = frame

    result_label.config(
        text=f"Predicted Sign: {sign}\nConfidence: {confidence:.1f}%"
    )

    root.after(
        30,
        update_camera
    )


# ==========================================
# STOP CAMERA
# ==========================================

def stop_camera():

    global camera
    global camera_running

    camera_running = False

    if camera is not None:

        camera.release()

        camera = None

    video_label.config(
        image=""
    )

    video_label.image = None


# ==========================================
# CLOSE APPLICATION
# ==========================================

def close_application():

    stop_camera()

    root.destroy()


# ==========================================
# GUI
# ==========================================

root = tk.Tk()

root.title(
    "Sign Language Detection"
)

root.geometry(
    "1000x700"
)

root.configure(
    bg="#f2f2f2"
)

title_label = tk.Label(
    root,
    text="Sign Language Detection",
    font=("Arial", 26, "bold"),
    bg="#f2f2f2"
)

title_label.pack(
    pady=15
)

time_label = tk.Label(
    root,
    text="Available Time: 6:00 PM - 10:00 PM",
    font=("Arial", 12),
    bg="#f2f2f2"
)

time_label.pack(
    pady=5
)

# Main area
main_frame = tk.Frame(
    root,
    bg="#f2f2f2"
)

main_frame.pack(
    pady=10
)

# Image section
left_frame = tk.Frame(
    main_frame,
    bg="white",
    width=450,
    height=450
)

left_frame.grid(
    row=0,
    column=0,
    padx=15
)

left_frame.pack_propagate(False)

tk.Label(
    left_frame,
    text="Upload Image",
    font=("Arial", 16, "bold"),
    bg="white"
).pack(
    pady=10
)

image_label = tk.Label(
    left_frame,
    text="No image selected",
    bg="white"
)

image_label.pack(
    expand=True
)

# Video section
right_frame = tk.Frame(
    main_frame,
    bg="white",
    width=450,
    height=450
)

right_frame.grid(
    row=0,
    column=1,
    padx=15
)

right_frame.pack_propagate(False)

tk.Label(
    right_frame,
    text="Real-Time Video",
    font=("Arial", 16, "bold"),
    bg="white"
).pack(
    pady=10
)

video_label = tk.Label(
    right_frame,
    text="Camera not started",
    bg="black",
    fg="white"
)

video_label.pack(
    expand=True
)

# Buttons
button_frame = tk.Frame(
    root,
    bg="#f2f2f2"
)

button_frame.pack(
    pady=15
)

tk.Button(
    button_frame,
    text="Upload Image",
    command=upload_image,
    font=("Arial", 12, "bold"),
    width=15
).grid(
    row=0,
    column=0,
    padx=10
)

tk.Button(
    button_frame,
    text="Start Camera",
    command=start_camera,
    font=("Arial", 12, "bold"),
    width=15
).grid(
    row=0,
    column=1,
    padx=10
)

tk.Button(
    button_frame,
    text="Stop Camera",
    command=stop_camera,
    font=("Arial", 12, "bold"),
    width=15
).grid(
    row=0,
    column=2,
    padx=10
)

tk.Button(
    button_frame,
    text="Exit",
    command=close_application,
    font=("Arial", 12, "bold"),
    width=15
).grid(
    row=0,
    column=3,
    padx=10
)

# Result
result_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 18, "bold"),
    bg="#f2f2f2"
)

result_label.pack(
    pady=10
)

root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)

print("OPENING GUI WINDOW...")

root.mainloop()