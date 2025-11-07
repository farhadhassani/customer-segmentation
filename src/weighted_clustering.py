"""
Weighted Clustering by Economic Value
- Weight customers by revenue, CLV, or other business metrics
- Use sample weights in clustering algorithms
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import warnings
warnings.filterwarnings('ignore')


def calculate_customer_weights(df, revenue_col=None, clv_col=None, 
                              default_weight=1.0):
    """
    Calculate customer weights based on economic value.
    
    Args:
        df: Customer DataFrame
        revenue_col: Revenue column name
        clv_col: Customer Lifetime Value column name
        default_weight: Default weight if no value columns
    
    Returns:
        Array of customer weights
    """
    weights = np.ones(len(df)) * default_weight
    
    if revenue_col and revenue_col in df.columns:
        # Normalize revenue to 0-1, then scale to 0.1-10 range
        revenue = df[revenue_col].fillna(0)
        revenue_norm = (revenue - revenue.min()) / (revenue.max() - revenue.min() + 1e-6)
        weights = 0.1 + revenue_norm * 9.9  # Scale to 0.1-10
        print(f"[OK] Using revenue-based weights (range: {weights.min():.2f} - {weights.max():.2f})")
    
    elif clv_col and clv_col in df.columns:
        # Normalize CLV
        clv = df[clv_col].fillna(0)
        clv_norm = (clv - clv.min()) / (clv.max() - clv.min() + 1e-6)
        weights = 0.1 + clv_norm * 9.9
        print(f"[OK] Using CLV-based weights (range: {weights.min():.2f} - {weights.max():.2f})")
    
    else:
        print(f"[WARNING] No revenue/CLV column found. Using uniform weights.")
    
    return weights


def weighted_kmeans(X, n_clusters, weights=None, n_init=50, random_state=42):
    """
    Perform weighted K-Means clustering.
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters
        weights: Sample weights (higher = more important)
        n_init: Number of initializations
        random_state: Random seed
    
    Returns:
        tuple: (model, labels)
    """
    print("="*70)
    print("WEIGHTED K-MEANS CLUSTERING")
    print("="*70)
    
    if weights is None:
        weights = np.ones(len(X))
        print("\n[WARNING] No weights provided. Using uniform weights.")
    else:
        print(f"\n[OK] Using weighted clustering")
        print(f"     Weight range: {weights.min():.2f} - {weights.max():.2f}")
        print(f"     Mean weight: {weights.mean():.2f}")
    
    # K-Means with sample weights
    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state
    )
    
    # For weighted K-Means, we can replicate samples proportionally
    # or use a custom implementation. Here we'll use replication.
    if not np.allclose(weights, 1.0):
        # Replicate samples based on weights (normalized to integers)
        weights_normalized = (weights / weights.min()).astype(int)
        weights_normalized = np.clip(weights_normalized, 1, 10)  # Cap at 10x
        
        X_weighted = np.repeat(X, weights_normalized, axis=0)
        labels_weighted = kmeans.fit_predict(X_weighted)
        
        # Map back to original samples
        labels = labels_weighted[np.cumsum(np.concatenate([[0], weights_normalized]))[:-1]]
    else:
        labels = kmeans.fit_predict(X)
    
    print(f"\n[OK] Clustering complete: {n_clusters} clusters")
    print(f"     Cluster sizes: {np.bincount(labels)}")
    
    return kmeans, labels


def weighted_gmm(X, n_components, weights=None, random_state=42):
    """
    Perform weighted Gaussian Mixture Model clustering.
    
    Note: GMM doesn't directly support sample weights, so we use replication.
    
    Args:
        X: Feature matrix
        n_components: Number of components
        weights: Sample weights
        random_state: Random seed
    
    Returns:
        tuple: (model, labels)
    """
    print("="*70)
    print("WEIGHTED GAUSSIAN MIXTURE MODEL")
    print("="*70)
    
    if weights is None:
        weights = np.ones(len(X))
        print("\n[WARNING] No weights provided. Using uniform weights.")
    else:
        print(f"\n[OK] Using weighted clustering")
        print(f"     Weight range: {weights.min():.2f} - {weights.max():.2f}")
    
    # Replicate samples based on weights
    if not np.allclose(weights, 1.0):
        weights_normalized = (weights / weights.min()).astype(int)
        weights_normalized = np.clip(weights_normalized, 1, 10)
        X_weighted = np.repeat(X, weights_normalized, axis=0)
    else:
        X_weighted = X
    
    # Fit GMM
    gmm = GaussianMixture(
        n_components=n_components,
        random_state=random_state,
        max_iter=100
    )
    gmm.fit(X_weighted)
    labels_weighted = gmm.predict(X_weighted)
    
    # Map back to original
    if not np.allclose(weights, 1.0):
        labels = labels_weighted[np.cumsum(np.concatenate([[0], weights_normalized]))[:-1]]
    else:
        labels = labels_weighted
    
    print(f"\n[OK] Clustering complete: {n_components} components")
    print(f"     Cluster sizes: {np.bincount(labels)}")
    
    return gmm, labels


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
    
    # Create sample weights (higher revenue customers)
    weights = np.random.exponential(2, len(X))
    
    # Weighted K-Means
    model, labels = weighted_kmeans(X, n_clusters=3, weights=weights)
    print(f"\nLabels: {labels[:10]}")

