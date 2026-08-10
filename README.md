## Task 4 — Sign Language Detection

```markdown
# Sign Language Detection

A CNN-based Sign Language Detection application that recognizes selected American Sign Language (ASL) alphabet signs from uploaded images and real-time webcam video.

## Features

- Upload an image for sign prediction
- Real-time webcam sign detection
- Predicted sign display
- Prediction confidence display
- GUI-based interface
- Recognition of selected ASL alphabet classes

## Supported Classes

The trained model currently supports:

A, B, C, D, E, F, G, H, I, L

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pillow
- Tkinter

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt

Run the GUI:

python gui.py

For webcam detection:

python detect.py
Dataset

The project uses the ASL Alphabet dataset obtained from Kaggle.

The complete dataset is not included in this repository because of its large size.

Project Structure
Task4_SignLanguageDetection/
├── dataset/
├── model/
├── output/
├── uploads/
├── icons/
├── detect.py
├── gui.py
├── train_model.py
├── requirements.txt
└── README.md
Model

A Convolutional Neural Network (CNN) was trained to classify the selected ASL alphabet signs.

Author

Sneha
