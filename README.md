# Handwritten Digit Recognizer

A beginner-friendly deep-learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Features
- Downloads MNIST automatically through TensorFlow.
- Trains a CNN and evaluates it on the test dataset.
- Saves the trained model in `models/mnist_cnn.keras`.
- Provides a Streamlit interface for uploading a digit image and viewing the prediction.

## Requirements
- Python 3.10 or 3.11 recommended.
- Internet connection for the first MNIST download and package installation.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's Python directly:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train the model
```powershell
python train.py
```
Training downloads MNIST the first time, trains the CNN, prints test accuracy, and saves the model.

## Run the application
```powershell
streamlit run app.py
```
Open the local URL shown in the terminal. Upload an image containing one handwritten digit.

## Project workflow
1. Load the MNIST dataset.
2. Normalize image pixel values.
3. Build a CNN with convolution, pooling, dense, and dropout layers.
4. Train and evaluate the model.
5. Save the model.
6. Preprocess an uploaded image and predict its digit.

## Important note
The app's image preprocessing is designed for simple, single-digit images. Handwriting style, image brightness, and alignment can affect predictions. This is a learning project, not a guaranteed OCR system.

## Suggested GitHub description
A CNN-based handwritten digit recognition system trained on MNIST, with a Streamlit app for image upload and prediction.
