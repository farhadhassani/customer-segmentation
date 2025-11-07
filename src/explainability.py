"""
Segment Explainability and Interpretability
- Decision tree rules
- Cluster medoids/prototypes
- SHAP values (if available)
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARNING] SHAP not available. Install with: pip install shap")


def extract_decision_rules(X, labels, feature_names=None, max_depth=3, random_state=42):
    """
    Extract human-readable decision rules using a decision tree.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        feature_names: List of feature names
        max_depth: Maximum tree depth
        random_state: Random seed
    
    Returns:
        dict: Decision rules and tree
    """
    print("="*70)
    print("DECISION TREE RULES EXTRACTION")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
        if feature_names is None:
            feature_names = list(X.columns) if hasattr(X, 'columns') else None
    
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    # Train decision tree
    print(f"\nTraining decision tree (max_depth={max_depth})...")
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    dt.fit(X, labels)
    
    # Extract rules
    tree_rules = export_text(dt, feature_names=feature_names)
    
    print("\n[OK] Decision Tree Rules:")
    print(tree_rules)
    
    # Feature importance
    feature_importance = pd.Series(dt.feature_importances_, index=feature_names)
    feature_importance = feature_importance.sort_values(ascending=False)
    
    print("\nFeature Importance (for cluster assignment):")
    for feat, imp in feature_importance.items():
        if imp > 0:
            print(f"   {feat:30s}: {imp:.4f}")
    
    # Visualize tree
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(dt, feature_names=feature_names, class_names=[f'Cluster_{i}' for i in np.unique(labels)],
              filled=True, ax=ax, fontsize=10)
    plt.title('Decision Tree for Cluster Assignment', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    return {
        'tree_rules': tree_rules,
        'tree': dt,
        'feature_importance': feature_importance,
        'figure': fig
    }


def find_cluster_medoids(X, labels, feature_names=None):
    """
    Find medoids (actual data points closest to cluster centers).
    
    Medoids are real customers that represent each cluster.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        feature_names: Feature names
    
    Returns:
        DataFrame: Medoid profiles
    """
    print("="*70)
    print("CLUSTER MEDOIDS (REPRESENTATIVE CUSTOMERS)")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        X = X_df.values
        if feature_names is None:
            feature_names = X_df.columns.tolist()
    else:
        X_df = pd.DataFrame(X)
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        X_df.columns = feature_names
    
    medoids = []
    medoid_indices = []
    
    for cluster_id in sorted(np.unique(labels)):
        if cluster_id < 0:  # Skip noise
            continue
        
        cluster_mask = labels == cluster_id
        cluster_data = X[cluster_mask]
        cluster_indices = np.where(cluster_mask)[0]
        
        # Compute cluster center (mean)
        cluster_center = cluster_data.mean(axis=0)
        
        # Find point closest to center (medoid)
        distances = np.linalg.norm(cluster_data - cluster_center, axis=1)
        medoid_idx_local = np.argmin(distances)
        medoid_idx_global = cluster_indices[medoid_idx_local]
        
        medoid = X[medoid_idx_global]
        medoids.append(medoid)
        medoid_indices.append(medoid_idx_global)
        
        print(f"\nCluster {cluster_id}:")
        print(f"   Medoid Index: {medoid_idx_global}")
        print(f"   Medoid Profile:")
        for feat, val in zip(feature_names, medoid):
            print(f"     {feat:30s}: {val:10.2f}")
    
    # Create DataFrame
    medoids_df = pd.DataFrame(medoids, columns=feature_names)
    medoids_df['Cluster'] = sorted([c for c in np.unique(labels) if c >= 0])
    medoids_df['Medoid_Index'] = medoid_indices
    
    return medoids_df


def shap_analysis(X, labels, feature_names=None, sample_size=100, random_state=42):
    """
    SHAP analysis for cluster assignment interpretability.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        feature_names: Feature names
        sample_size: Number of samples for SHAP (for performance)
        random_state: Random seed
    
    Returns:
        dict: SHAP results
    """
    if not SHAP_AVAILABLE:
        print("[WARNING] SHAP not available. Skipping SHAP analysis.")
        return None
    
    print("="*70)
    print("SHAP ANALYSIS FOR CLUSTER ASSIGNMENT")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        X = X_df.values
        if feature_names is None:
            feature_names = X_df.columns.tolist()
    else:
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    # Train a tree-based model for SHAP
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    model.fit(X, labels)
    
    # Sample data for SHAP (for performance)
    if len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        sample_indices = rng.choice(len(X), sample_size, replace=False)
        X_sample = X[sample_indices]
    else:
        X_sample = X
        sample_indices = np.arange(len(X))
    
    # Compute SHAP values
    print(f"\nComputing SHAP values for {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Summary plot
    if isinstance(shap_values, list):
        # Multi-class: use first class for summary
        shap_values_plot = shap_values[0]
    else:
        shap_values_plot = shap_values
    
    # Ensure dimensions match
    if shap_values_plot.shape[1] != X_sample.shape[1]:
        print(f"[WARNING] SHAP values shape mismatch. Skipping summary plot.")
        print(f"  SHAP shape: {shap_values_plot.shape}, X shape: {X_sample.shape}")
        return {
            'shap_values': shap_values,
            'explainer': explainer,
            'model': model,
            'figure': None
        }
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values_plot, X_sample, feature_names=feature_names, show=False)
    plt.title('SHAP Summary Plot - Feature Importance for Cluster Assignment', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    return {
        'shap_values': shap_values,
        'explainer': explainer,
        'model': model,
        'figure': plt.gcf()
    }


if __name__ == "__main__":
    # Test
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
    X_df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)
    
    # Decision rules
    rules = extract_decision_rules(X_df, labels, feature_names=['Feature_1', 'Feature_2'])
    
    # Medoids
    medoids = find_cluster_medoids(X_df, labels, feature_names=['Feature_1', 'Feature_2'])
    print(f"\nMedoids DataFrame:\n{medoids}")

