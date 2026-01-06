import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def check_data_quality(df):
    """Check basic data quality.Returns:Dictionary with quality metrics """
    quality = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum()
    }
    
    # Show columns with many missing values
    missing_percent = (df.isnull().sum() / len(df) * 100)
    high_missing = missing_percent[missing_percent > 20].index.tolist()
    
    if high_missing:
        quality['high_missing_columns'] = high_missing
    
    return quality

def encode_column(series):
    """
    Encode a categorical column to numbers.
    
    Example: ['prepaid', 'postpaid'] -> [0, 1]
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(series.astype(str))
    return encoded, encoder

def scale_features(df, features):
    """
    Scale numerical features to standard range.
    """
    scaler = StandardScaler()
    
    # Get numerical features
    num_features = [f for f in features if f in df.columns and 
                   df[f].dtype in ['int64', 'float64']]
    
    if num_features:
        df_scaled = df.copy()
        df_scaled[num_features] = scaler.fit_transform(df[num_features])
        return df_scaled, scaler
    
    return df, None

def save_to_csv(df, filename):
    """Save DataFrame to CSV with timestamp."""
    import os
    from datetime import datetime
    
    # Create directory if needed
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    base, ext = os.path.splitext(filename)
    timestamped_file = f"{base}_{timestamp}{ext}"
    
    df.to_csv(timestamped_file, index=False)
    print(f"Saved to: {timestamped_file}")
    
    return timestamped_file