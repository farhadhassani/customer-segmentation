"""
Data loading and preprocessing for Customer Segmentation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import *


def load_data(file_path=None):
    """
    Load customer segmentation dataset (supports CSV and Excel).
    
    Args:
        file_path: Path to data file. If None, uses config default.
    
    Returns:
        DataFrame: Loaded dataset
    """
    if file_path is None:
        # Try Excel first, then CSV
        if os.path.exists(DATA_FILE):
            file_path = DATA_FILE
        elif os.path.exists(DATA_FILE_CSV):
            file_path = DATA_FILE_CSV
        else:
            raise FileNotFoundError(
                f"Dataset not found at {DATA_FILE} or {DATA_FILE_CSV}\n"
                "Please place 'Credit Card Customer Data.xlsx' in the data/ directory"
            )
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found at {file_path}\n"
            "Please download the Credit Card Customer Data.xlsx file"
        )
    
    print(f"Loading data from {file_path}...")
    
    # Load Excel or CSV
    if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        try:
            df = pd.read_excel(file_path)
        except ImportError:
            print("[WARNING] openpyxl not installed. Install with: pip install openpyxl")
            raise
    else:
        df = pd.read_csv(file_path)
    
    # Clean column names (remove extra spaces)
    df.columns = df.columns.str.strip()
    
    print(f"[OK] Loaded {len(df):,} customers")
    print(f"  - Features: {df.shape[1]}")
    print(f"  - Columns: {list(df.columns)}")
    
    # Remove ID columns for analysis (but keep in original for reference)
    from src.config import ID_COLUMNS
    id_cols_present = [col for col in ID_COLUMNS if col in df.columns]
    
    if id_cols_present:
        print(f"\n[INFO] ID columns detected: {id_cols_present}")
        print(f"  These will be excluded from clustering but kept in the dataset")
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"\n[INFO] Found {duplicates} duplicate rows")
        print(f"  Removing duplicates...")
        df = df[~df.duplicated()].reset_index(drop=True)
        print(f"  [OK] Removed duplicates. New shape: {df.shape}")
    
    print(f"\nDataset Info:")
    print(df.info())
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nBasic Statistics:")
    print(df.describe())
    
    return df


def handle_outliers(df, columns=None, method='iqr'):
    """
    Handle outliers in the dataset.
    
    Args:
        df: Input DataFrame
        columns: List of columns to process. If None, processes all numeric columns.
        method: 'iqr' (Interquartile Range) or 'zscore'
    
    Returns:
        DataFrame: DataFrame with outliers handled
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\nHandling outliers using {method} method...")
    df_clean = df.copy()
    
    for col in columns:
        if col not in df.columns:
            continue
        
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            if outliers > 0:
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
                print(f"  {col}: Capped {outliers} outliers")
        
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers = (z_scores > 3).sum()
            if outliers > 0:
                df_clean[col] = df_clean[col].clip(
                    lower=df[col].quantile(0.01),
                    upper=df[col].quantile(0.99)
                )
                print(f"  {col}: Capped {outliers} outliers")
    
    print("[OK] Outliers handled")
    return df_clean


def preprocess_data(df, features=None, scale=True, scaler_type='standard'):
    """
    Preprocess data for clustering.
    
    Args:
        df: Input DataFrame
        features: List of features to use. If None, uses numeric columns.
        scale: Whether to scale features
        scaler_type: 'standard' or 'minmax'
    
    Returns:
        tuple: (X_scaled, scaler, feature_names)
    """
    print("\n" + "="*60)
    print("Data Preprocessing for Clustering")
    print("="*60)
    
    # Handle missing values
    print("\nHandling missing values...")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print("Missing values per column:")
        for col, count in missing[missing > 0].items():
            print(f"  {col}: {count:,} ({count/len(df)*100:.2f}%)")
            # Fill with median for numeric columns
            if df[col].dtype in ['int64', 'float64']:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"    Filled with median: {median_val:.2f}")
    
    # Select features
    if features is None:
        # Use all numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Exclude ID columns (from config)
        from src.config import ID_COLUMNS
        features = [col for col in numeric_cols if col not in ID_COLUMNS]
    
    # Filter available features
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < len(features):
        missing_features = set(features) - set(available_features)
        print(f"\n[WARNING] Missing features: {missing_features}")
        print(f"Using available features: {available_features}")
    
    X = df[available_features].copy()
    
    print(f"\n[OK] Selected {len(available_features)} features:")
    for feat in available_features:
        print(f"  - {feat}")
    
    # Handle outliers
    X = handle_outliers(X, columns=available_features, method='iqr')
    
    # Scale features
    scaler = None
    if scale:
        print(f"\nScaling features using {scaler_type} scaler...")
        if scaler_type == 'standard':
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=available_features, index=X.index)
        print("[OK] Features scaled")
    else:
        X_scaled = X
    
    return X_scaled, scaler, available_features


if __name__ == "__main__":
    print("Testing data loader...")
    try:
        df = load_data()
        X_scaled, scaler, features = preprocess_data(df)
        print("\n[OK] Data preprocessing test successful!")
        print(f"\nProcessed data shape: {X_scaled.shape}")
        
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("\nGenerating synthetic data for testing...")
        from src.generate_synthetic_data import generate_synthetic_customers
        df = generate_synthetic_customers(1000)
        X_scaled, scaler, features = preprocess_data(df)
        print("\n[OK] Synthetic data preprocessing successful!")

