"""
Uplift Analysis: Heterogeneous Treatment Effects (CATE)
Estimate treatment effects per segment before marketing activation
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

try:
    from econml.metalearners import TLearner, XLearner
    from econml.dml import CausalForestDML
    ECONML_AVAILABLE = True
except ImportError:
    ECONML_AVAILABLE = False
    print("[WARNING] econml not available. Install with: pip install econml")


def t_learner_uplift(X, treatment, outcome, cluster_labels=None):
    """
    Estimate uplift using T-Learner (two separate models).
    
    Args:
        X: Feature matrix
        treatment: Treatment indicator (0/1)
        outcome: Outcome variable
        cluster_labels: Optional cluster labels for segment analysis
    
    Returns:
        dict: Uplift estimates
    """
    print("="*70)
    print("UPLIFT ANALYSIS: T-LEARNER")
    print("="*70)
    
    if not ECONML_AVAILABLE:
        # Simple T-Learner implementation
        print("\n[WARNING] Using simple T-Learner (econml not available)")
        
        # Split by treatment
        X_treated = X[treatment == 1]
        y_treated = outcome[treatment == 1]
        X_control = X[treatment == 0]
        y_control = outcome[treatment == 0]
        
        # Train separate models
        model_treated = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model_control = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        
        model_treated.fit(X_treated, y_treated)
        model_control.fit(X_control, y_control)
        
        # Predict uplift (treated - control)
        uplift = model_treated.predict(X) - model_control.predict(X)
        
    else:
        # Use econml T-Learner
        t_learner = TLearner(
            models=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        )
        t_learner.fit(y=outcome, T=treatment, X=X)
        uplift = t_learner.effect(X)
    
    print(f"\n[OK] Uplift estimated for {len(X)} customers")
    print(f"     Mean uplift: {uplift.mean():.4f}")
    print(f"     Std uplift:  {uplift.std():.4f}")
    
    # Segment-level analysis
    if cluster_labels is not None:
        print("\nSegment-Level Uplift:")
        uplift_df = pd.DataFrame({
            'cluster': cluster_labels,
            'uplift': uplift
        })
        
        segment_uplift = uplift_df.groupby('cluster')['uplift'].agg(['mean', 'std', 'count'])
        print(segment_uplift)
        
        # Identify high-uplift segments
        high_uplift_segments = segment_uplift[segment_uplift['mean'] > segment_uplift['mean'].quantile(0.75)]
        print(f"\n[OK] High-uplift segments (top 25%):")
        print(high_uplift_segments)
        
        return {
            'uplift': uplift,
            'segment_uplift': segment_uplift,
            'high_uplift_segments': high_uplift_segments.index.tolist()
        }
    
    return {'uplift': uplift}


def x_learner_uplift(X, treatment, outcome, cluster_labels=None):
    """
    Estimate uplift using X-Learner (more robust to imbalance).
    
    Args:
        X: Feature matrix
        treatment: Treatment indicator
        outcome: Outcome variable
        cluster_labels: Optional cluster labels
    
    Returns:
        dict: Uplift estimates
    """
    print("="*70)
    print("UPLIFT ANALYSIS: X-LEARNER")
    print("="*70)
    
    if not ECONML_AVAILABLE:
        print("[ERROR] econml required for X-Learner. Install with: pip install econml")
        return None
    
    x_learner = XLearner(
        models=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        propensity_model=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    )
    
    x_learner.fit(y=outcome, T=treatment, X=X)
    uplift = x_learner.effect(X)
    
    print(f"\n[OK] Uplift estimated for {len(X)} customers")
    print(f"     Mean uplift: {uplift.mean():.4f}")
    
    if cluster_labels is not None:
        uplift_df = pd.DataFrame({
            'cluster': cluster_labels,
            'uplift': uplift
        })
        segment_uplift = uplift_df.groupby('cluster')['uplift'].agg(['mean', 'std', 'count'])
        print("\nSegment-Level Uplift:")
        print(segment_uplift)
        
        return {
            'uplift': uplift,
            'segment_uplift': segment_uplift
        }
    
    return {'uplift': uplift}


def validate_uplift_before_activation(X, treatment, outcome, cluster_labels,
                                     min_uplift_threshold=0.05):
    """
    Sanity check: Validate that segments show heterogeneous treatment effects
    before marketing activation.
    
    Args:
        X: Features
        treatment: Treatment indicator
        outcome: Outcome
        cluster_labels: Cluster assignments
        min_uplift_threshold: Minimum uplift to consider actionable
    
    Returns:
        dict: Validation results
    """
    print("="*70)
    print("UPLIFT VALIDATION: PRE-ACTIVATION SANITY CHECK")
    print("="*70)
    
    # Estimate uplift
    uplift_result = t_learner_uplift(X, treatment, outcome, cluster_labels)
    
    if 'segment_uplift' in uplift_result:
        segment_uplift = uplift_result['segment_uplift']
        
        # Check if segments show differential uplift
        uplift_range = segment_uplift['mean'].max() - segment_uplift['mean'].min()
        
        print(f"\nUplift Range Across Segments: {uplift_range:.4f}")
        
        if uplift_range > min_uplift_threshold:
            print(f"[OK] Segments show heterogeneous treatment effects!")
            print(f"     Range ({uplift_range:.4f}) > threshold ({min_uplift_threshold:.4f})")
            print(f"     Segments can be used for targeting")
        else:
            print(f"[WARNING] Segments show limited heterogeneity")
            print(f"     Range ({uplift_range:.4f}) <= threshold ({min_uplift_threshold:.4f})")
            print(f"     Consider revisiting segmentation")
        
        # Identify actionable segments
        actionable = segment_uplift[segment_uplift['mean'] > min_uplift_threshold]
        print(f"\nActionable Segments (uplift > {min_uplift_threshold}):")
        print(actionable)
        
        return {
            'uplift_range': uplift_range,
            'is_actionable': uplift_range > min_uplift_threshold,
            'actionable_segments': actionable.index.tolist(),
            'segment_uplift': segment_uplift
        }
    
    return uplift_result


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification
    X, _ = make_classification(n_samples=1000, n_features=10, random_state=42)
    
    # Simulate treatment and outcome
    treatment = np.random.binomial(1, 0.5, len(X))
    outcome = np.random.normal(0.1 * treatment, 1, len(X))
    
    # Simulate clusters
    from sklearn.cluster import KMeans
    clusters = KMeans(n_clusters=3, random_state=42).fit_predict(X)
    
    # Uplift analysis
    result = validate_uplift_before_activation(X, treatment, outcome, clusters)

