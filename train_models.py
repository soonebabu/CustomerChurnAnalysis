
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import time
import config
from utils import print_header

def split_train_test(X, y):
    """
    Split data into training and testing sets.
    """
    print_header("SPLITTING DATA")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )
    
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Testing set:  {X_test.shape[0]} samples")
    print(f"✓ Churn rate - Train: {y_train.mean():.1%}, Test: {y_test.mean():.1%}")
    
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train):
    """
    Train a Random Forest model.
    """
    print_header("TRAINING RANDOM FOREST")
    
    start_time = time.time()
    
    # Create model
    rf_model = RandomForestClassifier(
        n_estimators=100,      # Number of trees
        max_depth=10,          # Tree depth
        min_samples_split=5,   # Min samples to split
        min_samples_leaf=2,    # Min samples in leaf
        random_state=config.RANDOM_STATE,
        class_weight='balanced',  # Handle imbalanced data
        n_jobs=-1              # Use all CPU cores
    )
    
    print("Training...")
    rf_model.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    print(f"✓ Training time: {training_time:.1f} seconds")
    
    # Show feature importance
    if hasattr(rf_model, 'feature_importances_'):
        print("\nTop 5 important features:")
        importances = rf_model.feature_importances_
        top_indices = np.argsort(importances)[-5:][::-1]
        
        for i, idx in enumerate(top_indices):
            print(f"  {i+1}. Feature {idx}: {importances[idx]:.4f}")
    
    return rf_model

def train_xgboost(X_train, y_train):
    """
    Train an XGBoost model.
    """
    print_header("TRAINING XGBOOST")
    
    start_time = time.time()
    
    # Calculate class weights for imbalance
    non_churn = (y_train == 0).sum()
    churn = (y_train == 1).sum()
    scale_weight = non_churn / churn if churn > 0 else 1
    
    print(f"  Class balance: {non_churn} non-churn vs {churn} churn")
    print(f"  Using scale_pos_weight: {scale_weight:.1f}")
    
    # Create model
    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=config.RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='logloss',
        scale_pos_weight=scale_weight,
        n_jobs=-1
    )
    
    print("Training...")
    xgb_model.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    print(f"✓ Training time: {training_time:.1f} seconds")
    
    return xgb_model

def save_model(model, model_name, feature_names=None):
    """
    Save trained model to disk.
    """
    import os
    from datetime import datetime
    
    # Create save directory
    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
    
    # Create filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"{config.MODEL_SAVE_DIR}{model_name}_{timestamp}.pkl"
    
    # Prepare save data
    save_data = {
        'model': model,
        'model_name': model_name,
        'training_date': timestamp,
        'feature_names': feature_names
    }
    
    # Save
    joblib.dump(save_data, filename)
    
    print(f"✓ Model saved: {filename}")
    print(f"  Model type: {type(model).__name__}")
    
    return filename

def load_model(filename):
    """
    Load a saved model.
    """
    print(f"Loading model from {filename}...")
    
    try:
        loaded = joblib.load(filename)
        print(f"✓ Model loaded: {loaded['model_name']}")
        return loaded
    except Exception as e:
        print(f"✗ Failed to load: {e}")
        return None

def run_model_training(X, y):
    """
    Run complete model training pipeline.
    """
    print_header("MODEL TRAINING PIPELINE")
    
    # 1. Split data
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    
    # 2. Train Random Forest
    rf_model = train_random_forest(X_train, y_train)
    
    # 3. Train XGBoost
    xgb_model = train_xgboost(X_train, y_train)
    
    # 4. Save models
    print_header("SAVING MODELS")
    
    # Get feature names if available
    feature_names = list(X.columns) if hasattr(X, 'columns') else None
    
    rf_file = save_model(rf_model, "random_forest", feature_names)
    xgb_file = save_model(xgb_model, "xgboost", feature_names)
    
    print_header("TRAINING COMPLETE")
    
    return {
        'rf_model': rf_model,
        'xgb_model': xgb_model,
        'rf_file': rf_file,
        'xgb_file': xgb_file,
        'X_test': X_test,
        'y_test': y_test
    }

if __name__ == "__main__":
    print("This module trains models.")
    print("Run churn_model.py to use the complete pipeline.")