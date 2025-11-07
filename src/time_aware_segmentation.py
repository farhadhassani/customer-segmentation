"""
Time-Aware Segmentation
- Rolling window features (6-12 months)
- Trend features (3-month deltas)
- Monthly re-scoring capability
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def create_rolling_features(df, date_col, value_cols, window_months=6):
    """
    Create rolling window features for time-aware segmentation.
    
    Args:
        df: DataFrame with date and value columns
        date_col: Name of date column
        value_cols: List of value columns to aggregate
        window_months: Rolling window size in months
    
    Returns:
        DataFrame with rolling features
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    
    rolling_features = []
    
    for col in value_cols:
        # Rolling mean
        rolling_features.append(f'{col}_rolling_mean_{window_months}m')
        df[f'{col}_rolling_mean_{window_months}m'] = df.groupby('customer_id')[col].transform(
            lambda x: x.rolling(window=f'{window_months}M', on=df[date_col], min_periods=1).mean()
        )
        
        # Rolling std (volatility)
        rolling_features.append(f'{col}_rolling_std_{window_months}m')
        df[f'{col}_rolling_std_{window_months}m'] = df.groupby('customer_id')[col].transform(
            lambda x: x.rolling(window=f'{window_months}M', on=df[date_col], min_periods=1).std()
        )
        
        # Recency (days since last transaction)
        rolling_features.append(f'{col}_recency')
        df[f'{col}_recency'] = df.groupby('customer_id')[date_col].transform(
            lambda x: (x.max() - x).dt.days
        )
        
        # Frequency (transactions per month)
        rolling_features.append(f'{col}_frequency')
        df[f'{col}_frequency'] = df.groupby('customer_id')[date_col].transform(
            lambda x: 1 / ((x.max() - x.min()).days / 30.0 + 1e-6)
        )
    
    return df, rolling_features


def create_trend_features(df, value_cols, window_months=3):
    """
    Create trend features (3-month deltas) to capture lifecycle shifts.
    
    Args:
        df: DataFrame with time series data
        value_cols: List of value columns
        window_months: Trend window in months
    
    Returns:
        DataFrame with trend features
    """
    df = df.copy()
    trend_features = []
    
    for col in value_cols:
        # 3-month delta (current - 3 months ago)
        trend_col = f'{col}_delta_{window_months}m'
        trend_features.append(trend_col)
        
        # Calculate month-over-month change
        df[trend_col] = df.groupby('customer_id')[col].transform(
            lambda x: x.diff(periods=window_months)
        )
        
        # Trend direction (up/down/stable)
        trend_dir_col = f'{col}_trend_direction'
        trend_features.append(trend_dir_col)
        df[trend_dir_col] = pd.cut(
            df[trend_col],
            bins=[-np.inf, -0.1, 0.1, np.inf],
            labels=['down', 'stable', 'up']
        )
        
        # Trend magnitude (normalized)
        trend_mag_col = f'{col}_trend_magnitude'
        trend_features.append(trend_mag_col)
        df[trend_mag_col] = df[trend_col] / (df[col].abs() + 1e-6)
    
    return df, trend_features


def create_time_aware_features(df, date_col='date', 
                               spend_col='amount', 
                               utilization_col='utilization',
                               window_months=6):
    """
    Create comprehensive time-aware features for segmentation.
    
    Features include:
    - Recency, Frequency, Monetary (RFM)
    - Rolling statistics (mean, std)
    - Trend features (deltas, directions)
    - Volatility measures
    
    Args:
        df: Transaction/activity DataFrame
        date_col: Date column name
        spend_col: Spending amount column
        utilization_col: Credit utilization column
        window_months: Rolling window size
    
    Returns:
        DataFrame with aggregated time-aware features per customer
    """
    print("="*70)
    print("TIME-AWARE FEATURE ENGINEERING")
    print("="*70)
    
    # Ensure date column is datetime
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    
    # Create rolling features
    value_cols = [c for c in [spend_col, utilization_col] if c in df.columns]
    if value_cols:
        df, rolling_features = create_rolling_features(
            df, date_col, value_cols, window_months
        )
        print(f"\n[OK] Created {len(rolling_features)} rolling features")
    
    # Create trend features
    if value_cols:
        df, trend_features = create_trend_features(df, value_cols, window_months=3)
        print(f"[OK] Created {len(trend_features)} trend features")
    
    # Aggregate to customer level (latest snapshot)
    if 'customer_id' in df.columns:
        customer_features = df.groupby('customer_id').agg({
            **{col: 'last' for col in rolling_features + trend_features if col in df.columns},
            spend_col: ['sum', 'mean', 'std', 'count'] if spend_col in df.columns else {},
            utilization_col: ['mean', 'std', 'max'] if utilization_col in df.columns else {}
        }).reset_index()
        
        # Flatten column names
        customer_features.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                                    for col in customer_features.columns.values]
        
        print(f"\n[OK] Aggregated to {len(customer_features)} customers")
        print(f"     Total features: {len(customer_features.columns) - 1}")
        
        return customer_features
    else:
        print("[WARNING] No customer_id column found. Returning original DataFrame.")
        return df


def monthly_rescore(customers_df, model, feature_cols, date_col='snapshot_date'):
    """
    Re-score customers monthly with updated features.
    
    Args:
        customers_df: DataFrame with customer features
        model: Trained clustering model
        feature_cols: List of feature columns
        date_col: Date column for monthly snapshots
    
    Returns:
        DataFrame with updated cluster assignments
    """
    if date_col not in customers_df.columns:
        print("[WARNING] No date column found. Adding current date.")
        customers_df[date_col] = datetime.now()
    
    customers_df[date_col] = pd.to_datetime(customers_df[date_col])
    
    # Get latest snapshot per customer
    latest = customers_df.sort_values(date_col).groupby('customer_id').tail(1)
    
    # Predict clusters
    X = latest[feature_cols].values
    latest['cluster'] = model.predict(X)
    latest['cluster_prob'] = model.predict_proba(X).max(axis=1) if hasattr(model, 'predict_proba') else 1.0
    
    print(f"\n[OK] Re-scored {len(latest)} customers")
    print(f"     Cluster distribution:")
    print(latest['cluster'].value_counts().sort_index())
    
    return latest


if __name__ == "__main__":
    # Example usage
    dates = pd.date_range('2023-01-01', '2024-01-01', freq='D')
    sample_data = pd.DataFrame({
        'customer_id': np.random.randint(1, 100, len(dates)),
        'date': dates,
        'amount': np.random.exponential(100, len(dates)),
        'utilization': np.random.uniform(0, 1, len(dates))
    })
    
    features = create_time_aware_features(sample_data)
    print(f"\nSample features:\n{features.head()}")

