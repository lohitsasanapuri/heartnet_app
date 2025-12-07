def format_prediction(prob):
    if prob > 0.5:
        label = "Abnormal"
        confidence = prob * 100
        color = "red"
    else:
        label = "Normal"
        confidence = (1 - prob) * 100
        color = "green"
    return label, confidence, color
