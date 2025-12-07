
# Static metrics for demonstration purposes or cache
# These can be used when no live run has happened yet.

MODEL_METRICS = {
    "CNN Model 1 (Standard)": {
        "Train Accuracy": 0.98,
        "Val Accuracy": 0.96,
        "Test Accuracy": 0.95,
        "Precision": 0.94,
        "Recall": 0.96,
        "F1 Score": 0.95
    },
    "CNN Model 4 (Deep)": {
        "Train Accuracy": 0.96,
        "Val Accuracy": 0.94,
        "Test Accuracy": 0.93,
        "Precision": 0.92,
        "Recall": 0.94,
        "F1 Score": 0.93
    },
    "CNN Model 5 (Wide)": {
        "Train Accuracy": 0.97,
        "Val Accuracy": 0.95,
        "Test Accuracy": 0.94,
        "Precision": 0.93,
        "Recall": 0.95,
        "F1 Score": 0.94
    },
    "CNN Model 6 (Deep+Wide)": {
        "Train Accuracy": 0.95,
        "Val Accuracy": 0.93,
        "Test Accuracy": 0.92,
        "Precision": 0.91,
        "Recall": 0.93,
        "F1 Score": 0.92
    }
}

import numpy as np

def get_mock_history(epochs=40):
    x = np.arange(1, epochs + 1)
    # Simulate realistic learning curves
    acc = 0.5 + 0.45 * (1 - np.exp(-x/5)) + np.random.normal(0, 0.005, epochs)
    val_acc = 0.5 + 0.43 * (1 - np.exp(-x/5)) + np.random.normal(0, 0.01, epochs)
    
    loss = 1.0 * np.exp(-x/5) + np.random.normal(0, 0.01, epochs)
    val_loss = 1.1 * np.exp(-x/5) + np.random.normal(0, 0.02, epochs)
    
    return {
        "epochs": x,
        "accuracy": acc,
        "val_accuracy": val_acc,
        "loss": loss,
        "val_loss": val_loss
    }
