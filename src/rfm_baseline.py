"""
RFM Baseline: Traditional Recency, Frequency, Monetary segmentation
Compare ML clusters against RFM baseline to prove value
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def calculate_rfm(df, customer_col='customer_id', date_col='date',
                 amount_col='amount', recency_date=None):
    """
    Calculate RFM (Recency, Frequency, Monetary) scores.
    
    Args:
        df: Transaction DataFrame
        customer_col: Customer identifier
        date_col: Transaction date column
        amount_col: Transaction amount column
        recency_date: Reference date for recency (default: today)
    
    Returns:
        DataFrame with RFM scores per customer
    """
    print("="*70)
    print("RFM BASELINE CALCULATION")
    print("="*70)
    
    if recency_date is None:
        recency_date = datetime.now()
    
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Calculate RFM metrics
    rfm = df.groupby(customer_col).agg({
        date_col: lambda x: (recency_date - x.max()).days,  # Recency (days since last)
        customer_col: 'count',  # Frequency (transaction count)
        amount_col: 'sum'  # Monetary (total spend)
    }).reset_index()
    
    rfm.columns = [customer_col, 'Recency', 'Frequency', 'Monetary']
    
    # Create RFM scores (1-5 scale, higher is better)
    rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'), q=5, labels=[5,4,3,2,1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), q=5, labels=[1,2,3,4,5])
    
    # Convert to numeric
    rfm['R_Score'] = rfm['R_Score'].astype(int)
    rfm['F_Score'] = rfm['F_Score'].astype(int)
    rfm['M_Score'] = rfm['M_Score'].astype(int)
    
    # RFM Score (concatenated)
    rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
    
    # RFM Segment (simplified 2x2 grid)
    rfm['RFM_Segment'] = 'Low Value'
    rfm.loc[(rfm['R_Score'] >= 3) & (rfm['F_Score'] >= 3) & (rfm['M_Score'] >= 3), 'RFM_Segment'] = 'High Value'
    rfm.loc[(rfm['R_Score'] >= 3) & (rfm['F_Score'] < 3), 'RFM_Segment'] = 'At Risk'
    rfm.loc[(rfm['R_Score'] < 3) & (rfm['F_Score'] >= 3), 'RFM_Segment'] = 'Lost'
    
    print(f"\n[OK] Calculated RFM for {len(rfm)} customers")
    print(f"\nRFM Segment Distribution:")
    print(rfm['RFM_Segment'].value_counts())
    
    return rfm


def compare_rfm_vs_ml(rfm_segments, ml_clusters, outcome_col=None):
    """
    Compare RFM baseline vs ML clusters on downstream metrics.
    
    Args:
        rfm_segments: RFM segment labels
        ml_clusters: ML cluster labels
        outcome_col: Outcome column (churn, response, etc.)
    
    Returns:
        dict: Comparison metrics
    """
    print("="*70)
    print("RFM vs ML CLUSTER COMPARISON")
    print("="*70)
    
    comparison = {}
    
    # Segment distribution
    comparison['rfm_segments'] = pd.Series(rfm_segments).value_counts().to_dict()
    comparison['ml_clusters'] = pd.Series(ml_clusters).value_counts().to_dict()
    
    print("\nSegment Distribution:")
    print("RFM Segments:", comparison['rfm_segments'])
    print("ML Clusters:", comparison['ml_clusters'])
    
    # If outcome available, compare predictive power
    if outcome_col is not None and len(outcome_col) == len(rfm_segments):
        from sklearn.metrics import roc_auc_score
        
        # Encode segments/clusters as features
        rfm_encoded = pd.get_dummies(rfm_segments)
        ml_encoded = pd.get_dummies(ml_clusters)
        
        # Simple logistic regression to predict outcome
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        
        # RFM model
        if len(rfm_encoded.columns) > 1:
            rfm_model = LogisticRegression(random_state=42, max_iter=1000)
            rfm_scores = cross_val_score(rfm_model, rfm_encoded, outcome_col, 
                                        cv=5, scoring='roc_auc')
            comparison['rfm_auc'] = rfm_scores.mean()
        
        # ML cluster model
        if len(ml_encoded.columns) > 1:
            ml_model = LogisticRegression(random_state=42, max_iter=1000)
            ml_scores = cross_val_score(ml_model, ml_encoded, outcome_col,
                                       cv=5, scoring='roc_auc')
            comparison['ml_auc'] = ml_scores.mean()
        
        # Uplift
        if 'rfm_auc' in comparison and 'ml_auc' in comparison:
            comparison['uplift'] = comparison['ml_auc'] - comparison['rfm_auc']
            print(f"\n[OK] Predictive Power Comparison:")
            print(f"     RFM AUC: {comparison['rfm_auc']:.4f}")
            print(f"     ML AUC:  {comparison['ml_auc']:.4f}")
            print(f"     Uplift:  {comparison['uplift']:.4f}")
            
            if comparison['uplift'] > 0.05:
                print(f"     [OK] ML clusters show significant improvement!")
            elif comparison['uplift'] > 0:
                print(f"     [WARNING] ML clusters show marginal improvement")
            else:
                print(f"     [ERROR] ML clusters underperform RFM - revisit features/k")
    
    return comparison


if __name__ == "__main__":
    # Example usage
    dates = pd.date_range('2023-01-01', '2024-01-01', freq='D')
    sample_data = pd.DataFrame({
        'customer_id': np.random.randint(1, 100, len(dates)),
        'date': dates,
        'amount': np.random.exponential(100, len(dates))
    })
    
    rfm = calculate_rfm(sample_data)
    print(f"\nSample RFM:\n{rfm.head()}")

