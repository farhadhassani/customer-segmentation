"""
Advanced Feature Engineering and Preprocessing
- Distribution-aware transforms (Yeo-Johnson, QuantileTransformer)
- Multicollinearity detection (VIF)
- Business-meaningful feature engineering
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler, QuantileTransformer
from sklearn.base import BaseEstimator, TransformerMixin
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    VIF_AVAILABLE = True
except ImportError:
    VIF_AVAILABLE = False
    print("[WARNING] statsmodels not available. Install with: pip install statsmodels")


class RatioFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer business-meaningful ratio features"""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        """Add ratio features"""
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            # Assume column order: Avg_Credit_Limit, Total_Credit_Cards, 
            # Total_visits_bank, Total_visits_online, Total_calls_made
            df = pd.DataFrame(X, columns=[
                'Avg_Credit_Limit', 'Total_Credit_Cards', 'Total_visits_bank',
                'Total_visits_online', 'Total_calls_made'
            ])
        
        # Business-meaningful ratios
        if 'Total_Credit_Cards' in df.columns and 'Avg_Credit_Limit' in df.columns:
            # Credit limit per card (spending capacity per card)
            df['Credit_Limit_Per_Card'] = df['Avg_Credit_Limit'] / (df['Total_Credit_Cards'] + 1e-6)
        
        if 'Total_visits_online' in df.columns and 'Total_visits_bank' in df.columns:
            # Digital preference ratio
            total_visits = df['Total_visits_online'] + df['Total_visits_bank'] + 1e-6
            df['Digital_Ratio'] = df['Total_visits_online'] / total_visits
            df['Branch_Ratio'] = df['Total_visits_bank'] / total_visits
        
        if 'Total_calls_made' in df.columns and 'Avg_Credit_Limit' in df.columns:
            # Service intensity (calls per $1k credit limit)
            df['Calls_Per_1k_Limit'] = (df['Total_calls_made'] * 1000) / (df['Avg_Credit_Limit'] + 1e-6)
        
        if 'Total_visits_online' in df.columns and 'Total_Credit_Cards' in df.columns:
            # Digital engagement per card
            df['Online_Visits_Per_Card'] = df['Total_visits_online'] / (df['Total_Credit_Cards'] + 1e-6)
        
        if 'Total_visits_bank' in df.columns and 'Total_Credit_Cards' in df.columns:
            # Branch engagement per card
            df['Bank_Visits_Per_Card'] = df['Total_visits_bank'] / (df['Total_Credit_Cards'] + 1e-6)
        
        return df.values if not isinstance(X, pd.DataFrame) else df


def compute_vif(X, feature_names=None):
    """
    Compute Variance Inflation Factor (VIF) to detect multicollinearity.
    
    VIF > 10 indicates high multicollinearity (should remove features).
    VIF > 5 indicates moderate multicollinearity (consider removing).
    
    Args:
        X: Feature matrix (DataFrame or array)
        feature_names: List of feature names
    
    Returns:
        Series: VIF values for each feature
    """
    if not VIF_AVAILABLE:
        print("[WARNING] statsmodels not available. Skipping VIF calculation.")
        return None
    
    if isinstance(X, pd.DataFrame):
        X_df = X.copy()
        feature_names = X_df.columns.tolist()
    else:
        X_df = pd.DataFrame(X)
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X_df.shape[1])]
        X_df.columns = feature_names
    
    # Add constant for VIF calculation
    X_with_const = pd.DataFrame(X_df)
    
    vif_data = []
    for i, col in enumerate(feature_names):
        try:
            vif = variance_inflation_factor(X_with_const.values, i)
            vif_data.append(vif)
        except:
            vif_data.append(np.nan)
    
    vif_series = pd.Series(vif_data, index=feature_names, name='VIF')
    vif_series = vif_series.sort_values(ascending=False)
    
    return vif_series


def advanced_preprocessing_pipeline(X, method='yeo-johnson', check_vif=True, add_ratios=True):
    """
    Advanced preprocessing pipeline with distribution-aware transforms.
    
    Args:
        X: Input features (DataFrame)
        method: 'yeo-johnson' or 'quantile'
        check_vif: Whether to check for multicollinearity
        add_ratios: Whether to add ratio features
    
    Returns:
        tuple: (transformed_X, pipeline, feature_names)
    """
    print("="*70)
    print("ADVANCED FEATURE PREPROCESSING")
    print("="*70)
    
    X_original = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    
    # Step 1: Add ratio features
    if add_ratios:
        print("\n1. Engineering business-meaningful ratio features...")
        ratio_engineer = RatioFeatureEngineer()
        X_with_ratios = ratio_engineer.transform(X_original)
        if isinstance(X_with_ratios, pd.DataFrame):
            X_processed = X_with_ratios
        else:
            # Get new feature names
            new_cols = list(X_original.columns)
            if 'Total_Credit_Cards' in X_original.columns and 'Avg_Credit_Limit' in X_original.columns:
                new_cols.append('Credit_Limit_Per_Card')
            if 'Total_visits_online' in X_original.columns and 'Total_visits_bank' in X_original.columns:
                new_cols.extend(['Digital_Ratio', 'Branch_Ratio'])
            if 'Total_calls_made' in X_original.columns and 'Avg_Credit_Limit' in X_original.columns:
                new_cols.append('Calls_Per_1k_Limit')
            if 'Total_visits_online' in X_original.columns and 'Total_Credit_Cards' in X_original.columns:
                new_cols.append('Online_Visits_Per_Card')
            if 'Total_visits_bank' in X_original.columns and 'Total_Credit_Cards' in X_original.columns:
                new_cols.append('Bank_Visits_Per_Card')
            X_processed = pd.DataFrame(X_with_ratios, columns=new_cols, index=X_original.index)
        
        print(f"   [OK] Added {X_processed.shape[1] - X_original.shape[1]} ratio features")
        print(f"   Total features: {X_processed.shape[1]}")
    else:
        X_processed = X_original
    
    # Step 2: Check VIF
    if check_vif and VIF_AVAILABLE:
        print("\n2. Checking for multicollinearity (VIF)...")
        vif_scores = compute_vif(X_processed)
        if vif_scores is not None:
            print("\n   VIF Scores:")
            for feat, vif in vif_scores.items():
                if vif > 10:
                    status = "[HIGH] Remove"
                elif vif > 5:
                    status = "[MODERATE] Consider removing"
                else:
                    status = "[OK] Low"
                print(f"     {feat:30s}: {vif:6.2f} {status}")
            
            # Remove high VIF features
            high_vif_features = vif_scores[vif_scores > 10].index.tolist()
            if high_vif_features:
                print(f"\n   [WARNING] Removing {len(high_vif_features)} features with VIF > 10:")
                for feat in high_vif_features:
                    print(f"      - {feat}")
                X_processed = X_processed.drop(columns=high_vif_features)
    
    # Step 3: Distribution-aware transformation
    print(f"\n3. Applying {method} transformation...")
    if method == 'yeo-johnson':
        transformer = PowerTransformer(method='yeo-johnson', standardize=False)
    elif method == 'quantile':
        transformer = QuantileTransformer(output_distribution='normal', random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_transformed = transformer.fit_transform(X_processed)
    
    # Step 4: Robust scaling
    print("4. Applying RobustScaler (median/IQR)...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_transformed)
    
    # Create pipeline
    pipeline = Pipeline([
        ('ratio_engineer', RatioFeatureEngineer() if add_ratios else 'passthrough'),
        ('transformer', transformer),
        ('scaler', scaler)
    ])
    
    feature_names = X_processed.columns.tolist()
    X_final = pd.DataFrame(X_scaled, columns=feature_names, index=X_processed.index)
    
    print(f"\n[OK] Preprocessing complete!")
    print(f"   Original features: {X_original.shape[1]}")
    print(f"   Final features: {X_final.shape[1]}")
    print(f"   Samples: {X_final.shape[0]}")
    
    return X_final, pipeline, feature_names


if __name__ == "__main__":
    # Test
    from sklearn.datasets import make_classification
    X, _ = make_classification(n_samples=100, n_features=5, random_state=42)
    X_df = pd.DataFrame(X, columns=[f'Feature_{i}' for i in range(5)])
    
    X_processed, pipeline, features = advanced_preprocessing_pipeline(X_df)
    print(f"\nProcessed shape: {X_processed.shape}")

