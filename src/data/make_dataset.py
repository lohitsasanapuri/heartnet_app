import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.preprocessing import preprocess_audio
import argparse

def load_data_from_folder(folder_path):
    """
    Loads audio and labels from a single PhysioNet data folder.
    Expects REFERENCE.csv with 'filename,label' (no header usually, or handled).
    """
    ref_csv = os.path.join(folder_path, 'REFERENCE.csv')
    if not os.path.exists(ref_csv):
        print(f"Warning: No REFERENCE.csv found in {folder_path}")
        return [], []

    # Read CSV. PhysioNet 2016 REFERENCE.csv usually has no header: filename, label
    try:
        df = pd.read_csv(ref_csv, header=None, names=['filename', 'label'])
    except Exception as e:
        print(f"Error reading {ref_csv}: {e}")
        return [], []

    X_list = []
    y_list = []

    print(f"Processing {len(df)} files in {folder_path}...")
    
    for index, row in df.iterrows():
        fname = row['filename']
        label = row['label'] # 1 for abnormal, -1 for normal
        
        # Filename might or might not have .wav extension in CSV
        if not str(fname).endswith('.wav'):
            audio_path = os.path.join(folder_path, str(fname) + '.wav')
        else:
            audio_path = os.path.join(folder_path, str(fname))

        if os.path.exists(audio_path):
            # Preprocess
            spec = preprocess_audio(audio_path)
            if spec is not None:
                X_list.append(spec)
                
                # Map labels: -1 (Normal) -> 0, 1 (Abnormal) -> 1
                # Some datasets might have other codes, assuming -1/1 basic PhysioNet
                if label == -1:
                    y_list.append(0)
                elif label == 1:
                    y_list.append(1)
                else:
                    # Handle other cases if necessary, or skip
                     y_list.append(1) # Treat others as abnormal or exclude? Sticking to binary for now.
        else:
            # print(f"File not found: {audio_path}")
            pass

    return X_list, y_list

def make_dataset(raw_data_dir="data/raw", processed_data_dir="data/processed", test_size=0.2, val_size=0.1):
    """
    Iterates through all subfolders in raw_data_dir, processes audio, 
    concatenates data, and splits into train/val/test.
    """
    if not os.path.exists(processed_data_dir):
        os.makedirs(processed_data_dir)

    all_X = []
    all_y = []

    # Iterate over subdirectories (training-a, training-b, etc.)
    for root, dirs, files in os.walk(raw_data_dir):
        if 'REFERENCE.csv' in files:
            print(f"Found data folder: {root}")
            X_chunk, y_chunk = load_data_from_folder(root)
            all_X.extend(X_chunk)
            all_y.extend(y_chunk)

    if not all_X:
        print("No data found or processed.")
        return

    X = np.array(all_X)
    y = np.array(all_y)
    
    print(f"Total samples processed: {X.shape[0]}")
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Split: Train + (Val+Test)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=(test_size + val_size), random_state=42, stratify=y)
    
    # Split Val + Test
    # Calculate proportion of Val within Temp
    val_prop = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=(1.0 - val_prop), random_state=42, stratify=y_temp)

    print(f"Train set: {X_train.shape[0]}")
    print(f"Val set:   {X_val.shape[0]}")
    print(f"Test set:  {X_test.shape[0]}")

    # Save
    np.save(os.path.join(processed_data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(processed_data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(processed_data_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(processed_data_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(processed_data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(processed_data_dir, 'y_test.npy'), y_test)
    
    print(f"Processed data saved to {processed_data_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, default="data/raw")
    parser.add_argument("--out", type=str, default="data/processed")
    args = parser.parse_args()
    
    make_dataset(args.raw, args.out)
