import os
import argparse
import numpy as np
import tensorflow as tf
import gc
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight

from src.models.architectures import get_all_models

def load_data(data_dir):
    try:
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
        y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
        return X_train, y_train, X_val, y_val, X_test, y_test
    except FileNotFoundError:
        print(f"Error: Processed data not found in {data_dir}. Run 'src/data/make_dataset.py' first.")
        return None, None, None, None, None, None

def plot_history(history, model_name, output_dir):
    # Plot accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title(f'{model_name} Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{model_name} Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_history.png'))
    plt.close()

def evaluate_model(model, X_val, y_val, model_name, output_dir):
    y_pred_prob = model.predict(X_val)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # Classification Report
    print(f"--- {model_name} Evaluation ---")
    print(classification_report(y_val, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(output_dir, f'{model_name}_cm.png'))
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_val, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} ROC')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, f'{model_name}_roc.png'))
    plt.close()

def train(args):
    # Create directories
    if not os.path.exists(args.models_dir):
        os.makedirs(args.models_dir)
    if not os.path.exists(args.reports_dir):
        os.makedirs(args.reports_dir)
        
    # Load Data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(args.data_dir)
    if X_train is None:
        return

    # Check input shape
    input_shape = X_train.shape[1:] 
    print(f"Input Data Shape: {input_shape}")

    # Helper to force channel dimension if missing (e.g. (137, 310) -> (137, 310, 1))
    if len(input_shape) == 2:
        X_train = np.expand_dims(X_train, axis=-1)
        X_val = np.expand_dims(X_val, axis=-1)
        if X_test is not None:
             X_test = np.expand_dims(X_test, axis=-1)
        input_shape = X_train.shape[1:]

    all_models = get_all_models()
    
    target_models = [args.model] if args.model != 'all' else all_models.keys()
    
    for name in target_models:
        if name not in all_models:
            print(f"Model {name} not defined in architectures.")
            continue
            
        print(f"\nExample: Training {name}...")
        model_builder = all_models[name]
        try:
             model = model_builder(input_shape=input_shape)
        except Exception as e:
             # Fallback if specific input_shape not supported by some hardcoded archs
             # But here all accept input_shape
             print(f"Error building {name}: {e}")
             continue

        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        callbacks = [
            ModelCheckpoint(
                filepath=os.path.join(args.models_dir, f'{name}_best.keras'),
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1
            ),
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
        ]
        
        epochs = args.epochs if not args.debug else 1
        # In debug mode use smaller subset
        X_t = X_train[:100] if args.debug else X_train
        y_t = y_train[:100] if args.debug else y_train
        X_v = X_val[:20] if args.debug else X_val
        y_v = y_val[:20] if args.debug else y_val
        
        # Calculate Class Weights
        # Use full training set labels to compute weights (better representation)
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        print(f"Class Weights: {class_weights}")

        history = model.fit(
            X_t, y_t,
            validation_data=(X_v, y_v),
            epochs=epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        # Save History Plot
        plot_history(history, name, args.reports_dir)
        
        # Evaluate
        evaluate_model(model, X_v, y_v, name, args.reports_dir)
        
        print(f"Completed training {name}.")

        # --- FINAL EVALUATION & METRICS SAVING ---
        print("\n--- Calculating Comprehensive Metrics ---")
        
        # Prepare data for final eval (full sets, not debug subsets ideally, but respecting debug flag for speed)
        # In debug mode, we still evaluate on the 'test' slice of the debug subset
        if args.debug:
             X_eval_train = X_t
             y_eval_train = y_t
             X_eval_val = X_v
             y_eval_val = y_v
             # Mock test for debug
             X_eval_test = X_test[:20] if X_test is not None else X_v 
             y_eval_test = y_test[:20] if y_test is not None else y_v
        else:
             X_eval_train = X_train
             y_eval_train = y_train
             X_eval_val = X_val
             y_eval_val = y_val
             X_eval_test = X_test
             y_eval_test = y_test

        def get_metrics_dict(model, X, y):
             loss, acc = model.evaluate(X, y, verbose=0)
             y_pred_prob = model.predict(X, verbose=0)
             y_pred = (y_pred_prob > 0.5).astype(int)
             
             # Calculate advanced metrics
             report = classification_report(y, y_pred, output_dict=True, zero_division=0)
             # Extract weighted avg or macro avg, or positive class (1)
             # Usually user cares about '1' (Abnormal) or 'weighted avg'
             # Let's take Weighted Avg for overall performance
             precision = report['weighted avg']['precision']
             recall = report['weighted avg']['recall']
             f1 = report['weighted avg']['f1-score']
             
             cm = confusion_matrix(y, y_pred).tolist()
             
             return {
                 "Accuracy": acc,
                 "Loss": loss,
                 "Precision": precision,
                 "Recall": recall,
                 "F1 Score": f1,
                 "Confusion Matrix": cm
             }

        # Calculate metrics for all splits
        metrics_data = {}
        
        print("Evaluating on Train set...")
        metrics_data["Train"] = get_metrics_dict(model, X_eval_train, y_eval_train)
        
        print("Evaluating on Validation set...")
        metrics_data["Validation"] = get_metrics_dict(model, X_eval_val, y_eval_val)
        
        print("Evaluating on Test set...")
        metrics_data["Test"] = get_metrics_dict(model, X_eval_test, y_eval_test)
        
        # Save to JSON
        import json
        metrics_path = os.path.join(args.reports_dir, 'model_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_data, f, indent=4)
        print(f"Metrics saved to {metrics_path}")

        # CLEANUP to avoid OOM
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        print(f"Memory cleared after {name}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--reports_dir", type=str, default="reports")
    parser.add_argument("--model", type=str, default="all", help="Model name or 'all'")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--debug", action="store_true", help="Run quick debug cycle (1 epoch, subset data)")
    
    args = parser.parse_args()
    train(args)
