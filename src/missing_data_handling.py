"""
Missing Data Handling: Iterative imputation with missingness indicators
Avoid silent bias from missing data patterns
"""

import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')


def create_missingness_indicators(df, key_features=None):
    """
    Create missingness indicator flags for key features.
    
    Args:
        df: DataFrame
        key_features: List of key features to track (default: all with missing)
    
    Returns:
        DataFrame: Original data + missingness indicators
    """
    df = df.copy()
    
    if key_features is None:
        # Identify features with missing values
        missing_counts = df.isnull().sum()
        key_features = missing_counts[missing_counts > 0].index.tolist()
    
    if not key_features:
        print("[OK] No missing values found. No indicators created.")
        return df
    
    print("="*70)
    print("MISSINGNESS INDICATOR CREATION")
    print("="*70)
    print(f"\nCreating indicators for {len(key_features)} features with missing values")
    
    for feat in key_features:
        if df[feat].isnull().any():
            indicator_name = f'{feat}_is_null'
            df[indicator_name] = df[feat].isnull().astype(int)
            print(f"  Created: {indicator_name} ({df[indicator_name].sum()} missing)")
    
    return df


def iterative_imputation(df, feature_cols=None, add_indicators=True, random_state=42):
    """
    Perform iterative imputation with missingness indicators.
    
    Args:
        df: DataFrame with missing values
        feature_cols: Features to impute (default: all numeric)
        add_indicators: Whether to add missingness indicators
        random_state: Random seed
    
    Returns:
        tuple: (imputed_df, imputer)
    """
    print("="*70)
    print("ITERATIVE IMPUTATION")
    print("="*70)
    
    df = df.copy()
    
    # Select features to impute
    if feature_cols is None:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Check for missing values
    missing_counts = df[feature_cols].isnull().sum()
    features_with_missing = missing_counts[missing_counts > 0].index.tolist()
    
    if not features_with_missing:
        print("[OK] No missing values found. Returning original data.")
        return df, None
    
    print(f"\nFeatures with missing values: {len(features_with_missing)}")
    for feat in features_with_missing:
        pct_missing = missing_counts[feat] / len(df) * 100
        print(f"  {feat:30s}: {missing_counts[feat]:4d} ({pct_missing:5.1f}%)")
    
    # Add missingness indicators
    if add_indicators:
        df = create_missingness_indicators(df, key_features=features_with_missing)
        indicator_cols = [f'{feat}_is_null' for feat in features_with_missing]
        print(f"\n[OK] Added {len(indicator_cols)} missingness indicators")
    
    # Perform iterative imputation
    print("\nPerforming iterative imputation...")
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=10, random_state=random_state, n_jobs=-1),
        random_state=random_state,
        max_iter=10,
        verbose=0
    )
    
    # Impute only numeric features
    df_imputed = df.copy()
    df_imputed[feature_cols] = imputer.fit_transform(df[feature_cols])
    
    print(f"[OK] Imputation complete!")
    print(f"     Imputed {len(features_with_missing)} features")
    
    # Verify no missing values remain
    remaining_missing = df_imputed[feature_cols].isnull().sum().sum()
    if remaining_missing == 0:
        print(f"     [OK] No missing values remaining")
    else:
        print(f"     [WARNING] {remaining_missing} missing values remain")
    
    return df_imputed, imputer


def analyze_missing_patterns(df, key_features=None):
    """
    Analyze missing data patterns to understand bias.
    
    Args:
        df: DataFrame
        key_features: Features to analyze
    
    Returns:
        dict: Analysis results
    """
    print("="*70)
    print("MISSING DATA PATTERN ANALYSIS")
    print("="*70)
    
    if key_features is None:
        key_features = df.columns.tolist()
    
    missing_analysis = {}
    
    for feat in key_features:
        if df[feat].isnull().any():
            missing_pct = df[feat].isnull().sum() / len(df) * 100
            missing_analysis[feat] = {
                'count': df[feat].isnull().sum(),
                'percentage': missing_pct
            }
    
    if missing_analysis:
        print("\nMissing Value Summary:")
        for feat, stats in missing_analysis.items():
            print(f"  {feat:30s}: {stats['count']:4d} ({stats['percentage']:5.1f}%)")
        
        # Check for patterns (e.g., missing together)
        missing_matrix = df[list(missing_analysis.keys())].isnull()
        if missing_matrix.sum().sum() > 0:
            print("\nMissing Pattern Correlation:")
            missing_corr = missing_matrix.corr()
            print(missing_corr)
    else:
        print("\n[OK] No missing values found")
    
    return missing_analysis


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 1000),
        'feature2': np.random.normal(0, 1, 1000),
        'feature3': np.random.normal(0, 1, 1000)
    })
    
    # Introduce missing values
    sample_data.loc[sample_data.sample(100).index, 'feature1'] = np.nan
    sample_data.loc[sample_data.sample(50).index, 'feature2'] = np.nan
    
    # Analyze
    analyze_missing_patterns(sample_data)
    
    # Impute
    imputed, imputer = iterative_imputation(sample_data)
    print(f"\nImputed data shape: {imputed.shape}")

