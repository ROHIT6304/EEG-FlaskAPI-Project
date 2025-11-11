import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from scipy.signal import resample
import os

# ==========================================================
# 🧠 Load EEGNet Model
# ==========================================================
def load_eegnet_model(model_path="eegnet_model.h5"):
    """
    Load the trained EEGNet model for inference.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model not found: {model_path}")
    model = load_model(model_path, compile=False)
    print("✅ EEGNet model loaded successfully.")
    return model


# ==========================================================
# 🔧 EEG Preprocessing (matches training exactly)
# ==========================================================
def preprocess_eeg_input(eeg_input):
    """
    Preprocess EEG data (numpy array):
    - Handles both (3200, 32) and (32, 200) shapes
    - Downsample to 800 samples if needed
    - Normalize each channel
    - Take first 200 samples (1 window)
    - Reshape to (1, 32, 200, 1)
    """
    data = np.array(eeg_input, dtype=np.float32)
    print(f"🧾 Raw EEG shape: {data.shape}")

    # ---- Auto-detect orientation ----
    if data.shape == (32, 200):
        print("⚡ Detected preprocessed EEG (32×200) — skipping resampling.")
    else:
        # Fix orientation if channels are columns
        if data.shape[0] == 32:
            pass
        elif data.shape[1] == 32:
            data = data.T
        else:
            raise ValueError(f"❌ Invalid EEG shape: expected 32 channels, got {data.shape}")

        # Downsample to 800 points if longer
        if data.shape[1] != 800:
            print(f"📉 Resampling {data.shape[1]} → 800 samples...")
            data = resample(data, 800, axis=1)

        # Take first 200 samples (single window)
        data = data[:, :200]

    # ---- Normalize each channel ----
    ch_mean = data.mean(axis=1, keepdims=True)
    ch_std = data.std(axis=1, keepdims=True) + 1e-6
    data = (data - ch_mean) / ch_std

    # ---- Reshape for model ----
    data = data.reshape(1, 32, 200, 1)
    print(f"✅ Preprocessed EEG shape: {data.shape}")
    return data


# ==========================================================
# 📁 Load & Preprocess CSV File
# ==========================================================
def preprocess_csv_for_eegnet(csv_path):
    """
    Load EEG data from CSV and preprocess for EEGNet.
    Automatically detects if file is raw (3200x33) or preprocessed (32x200).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ EEG CSV not found: {csv_path}")

    print(f"📂 Loading EEG CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # Drop index or unnamed columns
    drop_cols = [c for c in df.columns if "unnamed" in c.lower()]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    eeg_data = df.values
    print(f"📊 Loaded EEG shape: {eeg_data.shape}")
    return preprocess_eeg_input(eeg_data)


# ==========================================================
# 🧩 Prediction Function
# ==========================================================
def predict_eeg_state(model, processed_eeg):
    """
    Predict the mental state using trained EEGNet model.
    """
    preds = model.predict(processed_eeg)
    pred_label = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds) * 100)

    label_map = {0: "Relaxed 🧘‍♂️", 1: "Arithmetic 🤯"}
    state = label_map.get(pred_label, f"Class {pred_label}")
    result = f"{state} ({confidence:.1f}% confidence)"
    print(f"🧠 Prediction: {result}")
    return result


# ==========================================================
# 🚀 One-step Helper for Flask API
# ==========================================================
def predict_from_csv(csv_path, model_path="eegnet_model.h5"):
    """
    Flask-friendly single function:
    Load model → preprocess CSV → predict → return string
    """
    model = load_eegnet_model(model_path)
    processed = preprocess_csv_for_eegnet(csv_path)
    return predict_eeg_state(model, processed)


# ==========================================================
# 🧪 Local Test Run
# ==========================================================
if __name__ == "__main__":
    test_file = "Relax_sub_7_trial3.csv"  # or "sample_eeg.csv"
    if os.path.exists(test_file):
        result = predict_from_csv(test_file)
        print(result)
    else:
        print("❌ Test CSV not found.")
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from scipy.signal import resample
import os

# ==========================================================
# 🧠 Load EEGNet Model
# ==========================================================
def load_eegnet_model(model_path="eegnet_model.h5"):
    """
    Load the trained EEGNet model for inference.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model not found: {model_path}")
    model = load_model(model_path, compile=False)
    print("✅ EEGNet model loaded successfully.")
    return model


# ==========================================================
# 🔧 EEG Preprocessing (matches training exactly)
# ==========================================================
def preprocess_eeg_input(eeg_input):
    """
    Preprocess EEG data (numpy array):
    - Handles both (3200, 32) and (32, 200) shapes
    - Downsample to 800 samples if needed
    - Normalize each channel
    - Take first 200 samples (1 window)
    - Reshape to (1, 32, 200, 1)
    """
    data = np.array(eeg_input, dtype=np.float32)
    print(f"🧾 Raw EEG shape: {data.shape}")

    # ---- Auto-detect orientation ----
    if data.shape == (32, 200):
        print("⚡ Detected preprocessed EEG (32×200) — skipping resampling.")
    else:
        # Fix orientation if channels are columns
        if data.shape[0] == 32:
            pass
        elif data.shape[1] == 32:
            data = data.T
        else:
            raise ValueError(f"❌ Invalid EEG shape: expected 32 channels, got {data.shape}")

        # Downsample to 800 points if longer
        if data.shape[1] != 800:
            print(f"📉 Resampling {data.shape[1]} → 800 samples...")
            data = resample(data, 800, axis=1)

        # Take first 200 samples (single window)
        data = data[:, :200]

    # ---- Normalize each channel ----
    ch_mean = data.mean(axis=1, keepdims=True)
    ch_std = data.std(axis=1, keepdims=True) + 1e-6
    data = (data - ch_mean) / ch_std

    # ---- Reshape for model ----
    data = data.reshape(1, 32, 200, 1)
    print(f"✅ Preprocessed EEG shape: {data.shape}")
    return data


# ==========================================================
# 📁 Load & Preprocess CSV File
# ==========================================================
def preprocess_csv_for_eegnet(csv_path):
    """
    Load EEG data from CSV and preprocess for EEGNet.
    Automatically detects if file is raw (3200x33) or preprocessed (32x200).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ EEG CSV not found: {csv_path}")

    print(f"📂 Loading EEG CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # Drop index or unnamed columns
    drop_cols = [c for c in df.columns if "unnamed" in c.lower()]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    eeg_data = df.values
    print(f"📊 Loaded EEG shape: {eeg_data.shape}")
    return preprocess_eeg_input(eeg_data)


# ==========================================================
# 🧩 Prediction Function
# ==========================================================
def predict_eeg_state(model, processed_eeg):
    """
    Predict the mental state using trained EEGNet model.
    """
    preds = model.predict(processed_eeg)
    pred_label = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds) * 100)

    label_map = {0: "Relaxed 🧘‍♂️", 1: "Arithmetic 🤯"}
    state = label_map.get(pred_label, f"Class {pred_label}")
    result = f"{state} ({confidence:.1f}% confidence)"
    print(f"🧠 Prediction: {result}")
    return result


# ==========================================================
# 🚀 One-step Helper for Flask API
# ==========================================================
def predict_from_csv(csv_path, model_path="eegnet_model.h5"):
    """
    Flask-friendly single function:
    Load model → preprocess CSV → predict → return string
    """
    model = load_eegnet_model(model_path)
    processed = preprocess_csv_for_eegnet(csv_path)
    return predict_eeg_state(model, processed)


# ==========================================================
# 🧪 Local Test Run
# ==========================================================
if __name__ == "__main__":
    test_file = "Relax_sub_7_trial3.csv"  # or "sample_eeg.csv"
    if os.path.exists(test_file):
        result = predict_from_csv(test_file)
        print(result)
    else:
        print("❌ Test CSV not found.")
