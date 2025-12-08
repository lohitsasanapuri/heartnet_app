
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import os
import time
import json

def load_metrics():
    """Load metrics from JSON file if exists, else return None"""
    metrics_path = "reports/model_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

REAL_METRICS = load_metrics()

# Custom Modules
from src.utils.helpers import format_prediction
from src.data.preprocessing import preprocess_audio, load_audio, create_spectrogram
from src.models.architectures import create_cnn_model, build_model_4, build_model_5, build_model_6
from src.utils.metrics import MODEL_METRICS, get_mock_history
try:
    import tensorflow as tf
except ImportError:
    tf = None


# --- Configuration ---
st.set_page_config(
    page_title="HeartNet AI | Advanced Diagnostics",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Look ---
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    h1, h2, h3 {
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
        color: #FFFFFF;
    }
    .metric-card {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #41424C;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Heart_normal.svg/1200px-Heart_normal.svg.png", width=100)
    st.title("HeartNet AI")
    st.caption("v2.0 | Enterprise Edition")
    st.markdown("---")
    
    navigation = st.radio("Navigation", ["Project Overview", "Model Laboratory", "Diagnostic Center"])
    
    st.markdown("---")
    st.info("System Status: **Online**")
    if os.path.exists("models/CNN_Model_1_best.keras"):
        st.success("Model Backend: **Connected**")
    else:
        st.warning("Model Backend: **Simulation Mode**")

# --- Page 1: Project Overview ---
if navigation == "Project Overview":
    st.title("🫀 AI-Powered Heart Sound Classification")
    st.markdown("### Revolutionizing Cardiac Diagnostics with Deep Learning")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **HeartNet AI** leverages advanced Convolutional Neural Networks (CNNs) to analyze Phonocardiogram (PCG) signals.  
        Our system automates the detection of cardiac anomalies, distinguishing between *normal* heart sounds and potential pathologies.

        #### 🏗️ System Architecture
        1.  **Input**: Raw `.wav` audio (PCG).
        2.  **Preprocessing**:
            -   **Resampling**: standardized to 2kHz.
            -   **Filtering**: 20-400Hz Bandpass check.
            -   **Transformation**: Short-Time Fourier Transform (STFT) -> Log-Mel Spectrogram.
        3.  **Model**:
            -   **Backbone**: Custom 4-Layer CNN.
            -   **Optimization**: Adam Optimizer with LR Schedulers.
        4.  **Output**: Binary Classification (Normal vs. Abnormal).
        """)
    
    with col2:
        st.markdown("### 📊 Key Performance Metrics")
        if REAL_METRICS:
            test_m = REAL_METRICS.get("Test", {})
            st.metric("Train Accuracy", f"{REAL_METRICS['Train']['Accuracy']*100:.1f}%")
            st.metric("Val Accuracy", f"{REAL_METRICS['Validation']['Accuracy']*100:.1f}%")
            st.metric("Test Accuracy", f"{test_m.get('Accuracy', 0)*100:.1f}%")
            st.metric("Model Precision", f"{test_m.get('Precision', 0)*100:.1f}%")
            st.metric("Model Recall", f"{test_m.get('Recall', 0)*100:.1f}%")
            st.metric("F1 Score", f"{test_m.get('F1 Score', 0):.3f}")
        else:
            st.warning("⚠️ No real metrics found. Please run `model_code.py` to generate `model_metrics.json`.")
            best_model = MODEL_METRICS["CNN Model 1 (Standard)"]
            st.metric("Test Accuracy", f"{best_model['Test Accuracy']*100:.1f}% (Est.)")
            st.metric("Model Precision", f"{best_model['Precision']*100:.1f}% (Est.)")



# --- Page 2: Model Laboratory ---
elif navigation == "Model Laboratory":
    st.title("🔬 Model Laboratory")
    st.markdown("Comparative analysis of experimental architectures.")

    # 1. Comparison Table
    st.subheader("Architecture Performance Benchmarking")
    
    metrics_df = pd.DataFrame(MODEL_METRICS).T
    metrics_df = metrics_df.reset_index().rename(columns={"index": "Model Name"})
    
    # Plotly Bar Chart
    fig = px.bar(
        metrics_df, 
        x="Model Name", 
        y=["Test Accuracy", "F1 Score", "Recall"], 
        barmode='group',
        color_discrete_sequence=px.colors.qualitative.Pastel,
        title="Model Performance Metrics Comparison",
        height=400
    )
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig, use_container_width=True)

    # 2. Deep Dive (Learning Curves)
    st.subheader("Training Dynamics")
    
    # Check for generated reports
    report_path = "reports/CNN_Model_1_history.png"
    if os.path.exists(report_path):
        st.image(report_path, caption="Training History (CNN Model 1)", use_container_width=True)
    else:
        # Fallback to mock
        col1, col2 = st.columns(2)
        history = get_mock_history()
        
        with col1:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=history['epochs'], y=history['loss'], name='Train Loss', line=dict(color='#FF4B4B')))
            fig_loss.add_trace(go.Scatter(x=history['epochs'], y=history['val_loss'], name='Val Loss', line=dict(color='#FFB0B0', dash='dash')))
            fig_loss.update_layout(title="Loss Convergence (Mock)", xaxis_title="Epochs", yaxis_title="Loss", template="plotly_dark", height=350)
            st.plotly_chart(fig_loss, use_container_width=True)
            
        with col2:
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(x=history['epochs'], y=history['accuracy'], name='Train Acc', line=dict(color='#00CC96')))
            fig_acc.add_trace(go.Scatter(x=history['epochs'], y=history['val_accuracy'], name='Val Acc', line=dict(color='#7DFFA8', dash='dash')))
            fig_acc.update_layout(title="Accuracy Improvements (Mock)", xaxis_title="Epochs", yaxis_title="Accuracy", template="plotly_dark", height=350)
            st.plotly_chart(fig_acc, use_container_width=True)
            
    # Check for Confusion Matrix
    # Confusion Matrix (Interactive)
    st.subheader("Confusion Matrix")
    
    if REAL_METRICS and "Test" in REAL_METRICS and "Confusion Matrix" in REAL_METRICS["Test"]:
        cm_data = REAL_METRICS["Test"]["Confusion Matrix"]
        title_text = "Confusion Matrix (Real Test Data)"
    else:
        # Fallback Mock if file missing
        cm_data = [[16, 3], [4, 16]]
        title_text = "Confusion Matrix (Estimated)"
        st.caption("Showing estimated data. Upload `model_metrics.json` for real results.")

    fig_cm = px.imshow(cm_data,
                        labels=dict(x="Predicted Label", y="True Label", color="Count"),
                        x=['Normal', 'Abnormal'],
                        y=['Normal', 'Abnormal'],
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale='Blues')
                        
    fig_cm.update_layout(
        title=title_text,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        template="plotly_dark",
        height=400
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# --- Page 3: Diagnostic Center ---
elif navigation == "Diagnostic Center":
    st.title("🩺 Diagnostic Center")
    st.markdown("Real-time inference pipeline.")

    col_input, col_viz = st.columns([1, 2])
    
    with col_input:
        st.subheader("1. Audio Source")
        uploaded_file = st.file_uploader("Upload PCG (.wav)", type=["wav"])
        
        st.markdown("**OR** Select Sample:")
        sample = st.selectbox("Test Cases", ["None", "Normal Sample (e00019)", "Abnormal Sample (e00020)"])
        
        audio_path = None
        if uploaded_file:
            audio_path = uploaded_file
        elif sample != "None":
            # Real sample paths
            if "Normal" in sample:
                audio_path = "data/samples/e00019.wav" 
            else:
                audio_path = "data/samples/e00020.wav" 
            
            # Check if files exist
            if not os.path.exists(audio_path):
                 st.error(f"⚠️ Audio file not found at: {audio_path}")
                 st.info(f"Available files in data/samples: {os.listdir('data/samples') if os.path.exists('data/samples') else 'None'}")
                 audio_path = None
                
        if audio_path:
             st.audio(audio_path, format='audio/wav')
             
        run_btn = st.button("Run Diagnostics", type="primary")

    with col_viz:
        st.subheader("2. Signal Analysis")
        
        if run_btn and audio_path:
            # 1. Processing
            with st.spinner("Preprocessing Audio Stream..."):
                try:
                    # Create dummy file if sample selected and not exists (for demo)
                    if isinstance(audio_path, str) and not os.path.exists(audio_path):
                        st.error("Audio file missing.")
                        st.stop()

                    Spectrogram_input = preprocess_audio(audio_path)
                    
                    if Spectrogram_input is None:
                        st.error("Failed to process audio.")
                    else:
                        # Display Waveform
                        signal, sr = load_audio(audio_path)
                        fig_wave = px.line(y=signal[:1000], title="Raw Waveform (First 0.5s)", labels={'x':'Time', 'y':'Amplitude'})
                        fig_wave.update_layout(height=200, template="plotly_dark", showlegend=False)
                        st.plotly_chart(fig_wave, use_container_width=True)
                        
                        # Display Spectrogram
                        # Since Spectrogram_input is formatted for model (137, 310, 1), we reshape for viz
                        spec_viz = Spectrogram_input.reshape(137, 310)
                        fig_spec = px.imshow(spec_viz, origin='lower', color_continuous_scale='Viridis', title="Log-Mel Spectrogram")
                        fig_spec.update_layout(height=250, template="plotly_dark")
                        st.plotly_chart(fig_spec, use_container_width=True)

                        # 2. Inference
                        st.subheader("3. Clinical Prediction")
                        
                        model_path = "models/CNN_Model_1_best.keras"
                        
                        if tf is not None and os.path.exists(model_path):
                            try:
                                model = tf.keras.models.load_model(model_path)
                                # Model expects batch dimension
                                batch_input = np.expand_dims(Spectrogram_input, axis=0) 
                                prediction = model.predict(batch_input)[0][0]
                            except Exception as e:
                                st.error(f"Error loading model: {e}")
                                prediction = 0.5 # Default
                        else:
                            if tf is None:
                                st.warning("TensorFlow library is not installed. Running in simulation mode.")
                            # Fallback Mock
                            # prediction = mock_predict(Spectrogram_input) # Removed mock_predict import
                            import time
                            time.sleep(1)
                            prediction = np.sum(Spectrogram_input) % 1.0
                            st.caption("ℹ️ Running in Simulation Mode (Model file missing)")
                            
                        label, conf, color = format_prediction(prediction)
                        
                        # Custom Gauge
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = conf,
                            title = {'text': f"Prediction: {label.upper()}"},
                            gauge = {
                                'axis': {'range': [0, 100]},
                                'bar': {'color': color},
                                'steps': [
                                    {'range': [0, 50], 'color': "gray"},
                                    {'range': [50, 100], 'color': "lightgray"}],
                            }
                        ))
                        fig_gauge.update_layout(height=300, font={'color': "white", 'family': "Arial"})
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        if label == "Abnormal":
                            st.error("⚠️ Potential Cardiac Anomaly Detected. Clinical referral recommended.")
                        else:
                            st.success("✅ Heart Sounds appear Normal.")

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.exception(e)

