"""
External Validity: Validate segments via downstream tasks
Train models with/without cluster labels and compare performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, calibration_curve
import warnings
warnings.filterwarnings('ignore')


def validate_segments_downstream(X, y, cluster_labels, task_name='churn',
                                 cv_folds=5, random_state=42):
    """
    Validate cluster segments by using them as features in downstream tasks.
    
    Args:
        X: Feature matrix (without cluster labels)
        y: Target variable (churn, delinquency, offer response, etc.)
        cluster_labels: Cluster assignments
        task_name: Name of downstream task
        cv_folds: Number of CV folds
        random_state: Random seed
    
    Returns:
        dict: Validation results
    """
    print("="*70)
    print(f"EXTERNAL VALIDITY: {task_name.upper()} PREDICTION")
    print("="*70)
    
    # Encode cluster labels as features
    cluster_encoded = pd.get_dummies(cluster_labels, prefix='cluster')
    
    # Model 1: Without cluster labels (baseline)
    print("\n1. Training baseline model (without cluster labels)...")
    model_baseline = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    baseline_auc = cross_val_score(model_baseline, X, y, cv=cv, scoring='roc_auc').mean()
    baseline_ap = cross_val_score(model_baseline, X, y, cv=cv, scoring='average_precision').mean()
    
    print(f"   Baseline AUC: {baseline_auc:.4f}")
    print(f"   Baseline AP:  {baseline_ap:.4f}")
    
    # Model 2: With cluster labels
    print("\n2. Training model with cluster labels...")
    X_with_clusters = pd.concat([pd.DataFrame(X), cluster_encoded], axis=1)
    
    model_with_clusters = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    cluster_auc = cross_val_score(model_with_clusters, X_with_clusters, y, cv=cv, scoring='roc_auc').mean()
    cluster_ap = cross_val_score(model_with_clusters, X_with_clusters, y, cv=cv, scoring='average_precision').mean()
    
    print(f"   With Clusters AUC: {cluster_auc:.4f}")
    print(f"   With Clusters AP:  {cluster_ap:.4f}")
    
    # Delta (improvement)
    delta_auc = cluster_auc - baseline_auc
    delta_ap = cluster_ap - baseline_ap
    
    print(f"\n3. Improvement:")
    print(f"   Delta AUC: {delta_auc:+.4f}")
    print(f"   Delta AP:  {delta_ap:+.4f}")
    
    # Interpretation
    if delta_auc > 0.05:
        status = "[OK] Significant improvement - segments are business-valid"
    elif delta_auc > 0.01:
        status = "[WARNING] Marginal improvement - segments may be useful"
    else:
        status = "[ERROR] No improvement - segments may not be meaningful"
    
    print(f"\n   {status}")
    
    # Feature importance (cluster contribution)
    model_with_clusters.fit(X_with_clusters, y)
    feature_importance = pd.Series(
        model_with_clusters.feature_importances_,
        index=X_with_clusters.columns
    ).sort_values(ascending=False)
    
    cluster_importance = feature_importance[feature_importance.index.str.startswith('cluster')]
    print(f"\n4. Cluster Feature Importance:")
    for cluster, imp in cluster_importance.items():
        print(f"   {cluster}: {imp:.4f}")
    
    return {
        'baseline_auc': baseline_auc,
        'baseline_ap': baseline_ap,
        'cluster_auc': cluster_auc,
        'cluster_ap': cluster_ap,
        'delta_auc': delta_auc,
        'delta_ap': delta_ap,
        'status': status,
        'cluster_importance': cluster_importance.to_dict()
    }


def validate_multiple_tasks(X, cluster_labels, tasks_dict, cv_folds=5, random_state=42):
    """
    Validate segments across multiple downstream tasks.
    
    Args:
        X: Feature matrix
        cluster_labels: Cluster assignments
        tasks_dict: Dict of {task_name: target_variable}
        cv_folds: CV folds
        random_state: Random seed
    
    Returns:
        DataFrame: Results summary
    """
    results = []
    
    for task_name, y in tasks_dict.items():
        result = validate_segments_downstream(
            X, y, cluster_labels, task_name, cv_folds, random_state
        )
        results.append({
            'Task': task_name,
            'Baseline_AUC': result['baseline_auc'],
            'With_Clusters_AUC': result['cluster_auc'],
            'Delta_AUC': result['delta_auc'],
            'Status': result['status']
        })
    
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*70)
    print("SUMMARY: EXTERNAL VALIDITY ACROSS TASKS")
    print("="*70)
    print(results_df.to_string(index=False))
    
    return results_df


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
    
    # Simulate cluster labels
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X)
    
    # Validate
    result = validate_segments_downstream(X, y, clusters, task_name='churn')
    print(f"\nResult: {result}")

