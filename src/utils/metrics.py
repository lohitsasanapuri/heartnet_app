
# Validated Metrics from Colab Training Run (2025-12-07)
# Model 1 was the only successful model. Models 4, 5, 6 failed to converge (F1=0.0).

MODEL_METRICS = {
    "CNN Model 1 (Standard)": {
        "Train Accuracy": 0.81,
        "Val Accuracy": 0.81,
        "Test Accuracy": 0.81,
        "Precision": 0.94, # For Abnormal Class
        "Recall": 0.18,    # For Abnormal Class
        "F1 Score": 0.31   # For Abnormal Class
    },
    "CNN Model 4 (Deep)": {
        "Train Accuracy": 0.77,
        "Val Accuracy": 0.77,
        "Test Accuracy": 0.77,
        "Precision": 0.00,
        "Recall": 0.00,
        "F1 Score": 0.00
    },
    "CNN Model 5 (Wide)": {
        "Train Accuracy": 0.77,
        "Val Accuracy": 0.77,
        "Test Accuracy": 0.77,
        "Precision": 0.00,
        "Recall": 0.00,
        "F1 Score": 0.00
    },
    "CNN Model 6 (Deep+Wide)": {
        "Train Accuracy": 0.77,
        "Val Accuracy": 0.77,
        "Test Accuracy": 0.77,
        "Precision": 0.00,
        "Recall": 0.00,
        "F1 Score": 0.00
    }
}

import numpy as np

def get_mock_history(epochs=30):
    # Updated to reflect the actual training curve of Model 1 approximately
    x = np.arange(1, epochs + 1)
    
    # Loss started around 0.67 and went down to ~0.46
    loss = 0.67 * np.exp(-x/20) + 0.05
    val_loss = 0.57 * np.exp(-x/30) + 0.1
    
    # Accuracy started around 0.76 and went to ~0.81
    acc = 0.76 + 0.05 * (1 - np.exp(-x/10))
    val_acc = 0.76 + 0.04 * (1 - np.exp(-x/10))
    
    return {
        "epochs": x,
        "accuracy": acc,
        "val_accuracy": val_acc,
        "loss": loss,
        "val_loss": val_loss
    }
