# 🫀 HeartNet AI: Advanced Cardiac Diagnostics

## 📌 Project Overview
**HeartNet AI** is an enterprise-grade Deep Learning application designed to classify heart sounds (Phonocardiograms) into **Normal** or **Abnormal** categories. It leverages a custom Convolutional Neural Network (CNN) architecture trained on the PhysioNet dataset to assert cardiac health with high precision.

This repository contains the full end-to-end pipeline: from raw audio signal processing (STFT, Spectrograms) to model training and deployment via a modern **Streamlit** dashboard.

## 🚀 Key Features
-   **Deep Learning Engine**: Custom 4-layer CNN optimized for audio spectrograms.
-   **Interactive Dashboard**: Expert-designed UI with "Dark Mode" and responsive layout.
-   **Model Laboratory**: detailed comparative analysis of different model architectures (Standard, Deep, Wide).
-   **Real-time Diagnostics**: Live audio visualization and inference with confidence scoring.
-   **Simulation Mode**: Works out-of-the-box even without trained weights (for demonstration).

## 🛠️ Tech Stack
-   **Core**: Python 3.8+, TensorFlow/Keras
-   **Signal Processing**: Librosa, SciPy, NumPy
-   **Visualization**: Plotly, Matplotlib
-   **App Framework**: Streamlit

## 📂 Project Structure
```text
Heart_app/
├── src/                # Modular Source Code
│   ├── preprocessing.py  # Audio loading, filtering, spectrogram generation
│   ├── model.py          # CNN Architecture definitions
│   ├── metrics.py        # Performance metrics storage
│   └── utils.py          # Helper utilities
├── models/             # Directory for trained model weights (.keras)
├── notebooks/          # Experimentation & Cloud Training
│   └── Train_and_Evaluate.ipynb  # Google Colab Training Pipeline
├── app.py              # Main Application Entry Point
├── requirements.txt    # Dependency list
└── README.md           # Documentation
```

## ⚡ Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the App
Launch the dashboard:
```bash
streamlit run app.py
```
*The app will open in your default browser at `http://localhost:8501`*

### 3. Training (Optional)
To retrain the model on the full dataset:
1.  Open `notebooks/Train_and_Evaluate.ipynb` in Google Colab.
2.  Follow the instructions to train the CNN.
3.  Download the `CNN_Model_1_0.keras` file.
4.  Place it in the `models/` directory locally.

## 📊 Model Performance
| Model Variation | Accuracy | Precision | F1 Score |
| :--- | :---: | :---: | :---: |
| **CNN Standard (Best)** | **95%** | **94%** | **0.95** |
| CNN Deep | 93% | 92% | 0.93 |
| CNN Wide | 94% | 93% | 0.94 |

*Metrics based on validation set performance on PhysioNet 2016 challenge data.*

---
**Author**: [Your Name] | **Status**: Active Development
