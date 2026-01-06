

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import config
from utils import print_header, check_data_quality

def load_data(filepath):
    """Load customer data from CSV. """
    print_header("LOADING DATA")
    
    try:
        df = pd.read_csv(
            filepath,
            dtype={'user_number': str, 'cust_id': str},
            low_memory=False
        )
        
        print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Show basic info
        quality = check_data_quality(df)
        print(f"  Missing values: {quality['missing_values']}")
        print(f"  Duplicate rows: {quality['duplicate_rows']}")
        
        return df
        
    except Exception as e:
        print(f"  Failed to load data: {e}")
        return None

def handle_missing_values(df):
    """ Fill missing values in the data."""
    print_header("HANDLING MISSING VALUES")
    
    df_clean = df.copy()
    
    for feature in config.FEATURES_TO_USE:
        if feature not in df_clean.columns:
            continue
            
        missing = df_clean[feature].isnull().sum()
        if missing == 0:
            continue
            
        print(f"  {feature}: {missing} missing")
        
        # Fill based on data type
        if df_clean[feature].dtype in ['int64', 'float64']:
            # Numbers: use median
            fill_value = df_clean[feature].median()
            df_clean[feature] = df_clean[feature].fillna(fill_value)
            print(f"    → Filled with median: {fill_value}")
        else:
            # Text: use most common value
            fill_value = df_clean[feature].mode()[0]
            df_clean[feature] = df_clean[feature].fillna(fill_value)
            print(f"    → Filled with: '{fill_value}'")
    
    return df_clean

def encode_categorical(df):
    """Convert text categories to numbers."""
    print_header("ENCODING CATEGORICAL FEATURES")
    
    df_encoded = df.copy()
    encoders = {}
    
    for feature in config.FEATURES_TO_USE:
        if feature not in df_encoded.columns:
            continue
            
        # Check if it's categorical (text)
        if df_encoded[feature].dtype == 'object':
            print(f"  Encoding {feature}...")
            
            encoder = LabelEncoder()
            df_encoded[feature] = encoder.fit_transform(
                df_encoded[feature].astype(str)
            )
            encoders[feature] = encoder
    
    print(f"  Encoded {len(encoders)} categorical features")
    return df_encoded, encoders

def scale_features(df):
    """ Scale numerical features to similar ranges. """
    print_header("SCALING NUMERICAL FEATURES")
    
    df_scaled = df.copy()
    scaler = StandardScaler()
    
    # Find numerical features
    num_features = []
    for feature in config.FEATURES_TO_USE:
        if feature in df_scaled.columns:
            if df_scaled[feature].dtype in ['int64', 'float64']:
                num_features.append(feature)
    
    if num_features:
        print(f"  Scaling {len(num_features)} numerical features")
        df_scaled[num_features] = scaler.fit_transform(df_scaled[num_features])
    
    return df_scaled, scaler

def create_churn_target(df):
    """Create target variable: 1 = churn, 0 = no churn. """
    print_header("CREATING CHURN TARGET")
    
    df_with_target = df.copy()
    
    # Method 1: Check user_state
    if 'user_state' in df.columns:
        churn_states = ['inactive', 'churned', 'terminated', 'suspended', 'frozen']
        states_lower = df['user_state'].astype(str).str.lower()
        df_with_target['churn'] = states_lower.isin(churn_states).astype(int)
        print("  Created target from user_state")
    
    # Method 2: Check 3-month revenue
    elif 'three_month_revenue' in df.columns:
        df_with_target['churn'] = (df['three_month_revenue'] == 0).astype(int)
        print("  Created target from 3-month revenue")
    
    # Method 3: Check possible_churn flag
    elif 'possible_churn' in df.columns:
        df_with_target['churn'] = (df['possible_churn'] == 'Y').astype(int)
        print("  Created target from possible_churn")
    
    else:
        # Fallback: random (for testing only)
        print("  No churn indicator found - using random target")
        np.random.seed(config.RANDOM_STATE)
        df_with_target['churn'] = np.random.choice([0, 1], len(df), p=[0.85, 0.15])
    
    # Show churn rate
    churn_rate = df_with_target['churn'].mean()
    print(f"  Churn rate: {churn_rate:.1%} ({df_with_target['churn'].sum()} customers)")
    
    return df_with_target

def prepare_final_data(df):
    """Final preparation: create X and y. """
    print_header("FINAL DATA PREPARATION")
    
    # Get available features
    available_features = []
    for feature in config.FEATURES_TO_USE:
        if feature in df.columns:
            available_features.append(feature)
        else:
            print(f"    {feature} not in data - skipping")
    
    print(f"  Using {len(available_features)} features")
    
    # Features (X)
    X = df[available_features].copy()
    
    # Target (y)
    if 'churn' not in df.columns:
        print("  ERROR: No 'churn' column found")
        return None, None, None
    
    y = df['churn'].copy()
    
    # Customer IDs (for reference)
    cust_ids = df['cust_id'].copy() if 'cust_id' in df.columns else None
    
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    
    return X, y, cust_ids

def run_data_preparation():
    """Run complete data preparation pipeline."""
    print_header("DATA PREPARATION PIPELINE")
    
    # 1. Load data
    df = load_data(config.DATA_FILE)
    if df is None:
        return None, None, None
    
    # 2. Handle missing values
    df_clean = handle_missing_values(df)
    
    # 3. Create target variable
    df_target = create_churn_target(df_clean)
    
    # 4. Encode categorical features
    df_encoded, encoders = encode_categorical(df_target)
    
    # 5. Scale numerical features
    df_scaled, scaler = scale_features(df_encoded)
    
    # 6. Final preparation
    X, y, cust_ids = prepare_final_data(df_scaled)
    
    print_header("DATA PREP COMPLETE")
    
    return X, y, cust_ids

if __name__ == "__main__":
    # Run data preparation
    X, y, cust_ids = run_data_preparation()
    
    if X is not None:
        print("\n  Data ready for modeling!")
        print(f"  Features: {X.shape[1]}")
        print(f"  Samples: {X.shape[0]}")
        print(f"  Churn rate: {y.mean():.1%}")