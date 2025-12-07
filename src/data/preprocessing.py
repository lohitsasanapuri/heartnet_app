import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal
import matplotlib.pyplot as plt
from PIL import Image
import io
import os

def load_audio(file_path, target_sr=2000):
    """
    Loads an audio file and resamples it to the target sample rate using Scipy.
    """
    try:
        sr, signal = wavfile.read(file_path)
        
        # Scipy reads as int16 usually, normalize to float -1..1
        if signal.dtype == np.int16:
            signal = signal.astype(np.float32) / 32768.0
        elif signal.dtype == np.int32:
             signal = signal.astype(np.float32) / 2147483648.0
        
        # Handle multi-channel
        if len(signal.shape) > 1:
            signal = signal[:, 0]
            
        if sr != target_sr:
            # Calculate number of samples after resampling
            num_samples = int(len(signal) * target_sr / sr)
            signal = scipy.signal.resample(signal, num_samples)
            sr = target_sr
            
        return signal, sr
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None, None

def band_pass_filter(signal_data, sample_rate, low_freq=20, high_freq=400, order=4):
    """
    Applies a band-pass filter to the signal.
    """
    nyquist = 0.5 * sample_rate
    low = low_freq / nyquist
    high = high_freq / nyquist
    b, a = scipy.signal.butter(order, [low, high], btype='band')
    return scipy.signal.filtfilt(b, a, signal_data)

def create_spectrogram(signal_data, sr, n_fft=128, hop_length=None, win_length=None):
    """
    Generates a log-mel spectrogram from the signal using Scipy.
    Note: Scipy STFT returns (f, t, Zxx).
    """
    if win_length is None:
        win_length = int(0.064 * sr) # 64 ms
    if hop_length is None:
        hop_length = win_length // 2 # 50% overlap

    f, t, Zxx = scipy.signal.stft(signal_data, fs=sr, nperseg=win_length, noverlap=hop_length, nfft=n_fft)
    
    # Magnitude
    mag = np.abs(Zxx)
    
    # Convert to dB
    ref_value = np.max(mag)
    if ref_value == 0:
        ref_value = 1e-10
    
    S_db = 20 * np.log10(np.maximum(mag, 1e-10) / ref_value)
    
    return S_db

def save_spectrogram_image(S_db, sr, output_path=None):
    """
    Saves the spectrogram as an image (without axes/margins) for model input.
    Returns the image object.
    """
    plt.figure(figsize=(12, 6))
    
    # We display the spectrogram. S_db from scipy is (freq, time)
    # Origin lower to have low freq at bottom
    plt.imshow(S_db, aspect='auto', origin='lower', cmap='viridis')
    
    plt.axis('off')
    plt.margins(0)
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    plt.close()
    
    image = Image.open(buf)
    # Resize to match model input shape (310, 137)
    image = image.resize((310, 137), Image.Resampling.LANCZOS)
    
    if output_path:
        image.save(output_path)
        
    return image

def preprocess_audio(file_path, target_sr=2000, target_length=16000):
    """
    Full pipeline: Load -> Pad/Crop -> Filter -> Spectrogram
    Returns the processed spectrogram image ready for model inference (as a numpy array).
    """
    try:
        signal, sr = load_audio(file_path, target_sr)
        if signal is None:
            return None

        # Pad or crop to target length
        if len(signal) < target_length:
            signal = np.pad(signal, (0, target_length - len(signal)), mode='constant')
        else:
            signal = signal[:target_length]
            
        filtered_signal = band_pass_filter(signal, sr)
        
        # Spectrogram
        S_db = create_spectrogram(filtered_signal, sr)
        
        image = save_spectrogram_image(S_db, sr)
        
        # Convert to numpy array and normalize
        img_array = np.array(image).astype('float32') / 255.0
        
        # Convert to single channel (Grayscale) if needed
        if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
             image = image.convert('L') # Convert to grayscale
             img_array = np.array(image).astype('float32') / 255.0
             img_array = img_array.reshape(137, 310, 1)
             
        return img_array
    except Exception as e:
        print(f"Preprocessing Error: {e}")
        return None
