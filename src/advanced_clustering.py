"""
Advanced Clustering with BIC-driven model selection and HDBSCAN
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("[WARNING] hdbscan not available. Install with: pip install hdbscan")


def bic_driven_gmm_selection(X, k_range=range(1, 11), covariance_type='full', random_state=42):
    """
    Select optimal k using BIC (Bayesian Information Criterion).
    
    Lower BIC is better. BIC penalizes model complexity.
    
    Args:
        X: Feature matrix
        k_range: Range of k values to test
        covariance_type: 'full', 'tied', 'diag', 'spherical'
        random_state: Random seed
    
    Returns:
        dict: Results with optimal k and BIC values
    """
    print("="*70)
    print("BIC-DRIVEN GMM MODEL SELECTION")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    bics = []
    aics = []
    log_likelihoods = []
    
    print(f"\nTesting k from {min(k_range)} to {max(k_range)}...")
    
    for k in k_range:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            max_iter=100
        )
        gmm.fit(X)
        
        bic = gmm.bic(X)
        aic = gmm.aic(X)
        ll = gmm.score(X)  # Log likelihood
        
        bics.append(bic)
        aics.append(aic)
        log_likelihoods.append(ll)
        
        print(f"  k={k:2d}: BIC={bic:10.2f}, AIC={aic:10.2f}, Log-Likelihood={ll:8.2f}")
    
    # Find optimal k (minimum BIC)
    optimal_k_idx = np.argmin(bics)
    optimal_k = list(k_range)[optimal_k_idx]
    
    print(f"\n[OK] Optimal k = {optimal_k} (BIC = {bics[optimal_k_idx]:.2f})")
    
    # Calculate delta BIC
    if len(bics) > 1:
        delta_bic = bics[optimal_k_idx] - min([b for i, b in enumerate(bics) if i != optimal_k_idx])
        print(f"   Delta BIC = {delta_bic:.2f} (difference from next best)")
    
    return {
        'optimal_k': optimal_k,
        'bics': dict(zip(k_range, bics)),
        'aics': dict(zip(k_range, aics)),
        'log_likelihoods': dict(zip(k_range, log_likelihoods)),
        'optimal_bic': bics[optimal_k_idx]
    }


def hdbscan_clustering(X, min_cluster_size=None, min_samples=None):
    """
    HDBSCAN clustering for irregular shapes and noise detection.
    
    Args:
        X: Feature matrix
        min_cluster_size: Minimum cluster size (default: 5% of samples)
        min_samples: Minimum samples in neighborhood (default: min_cluster_size)
    
    Returns:
        dict: Clustering results
    """
    if not HDBSCAN_AVAILABLE:
        print("[WARNING] HDBSCAN not available. Skipping.")
        return None
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    n_samples = len(X)
    
    if min_cluster_size is None:
        min_cluster_size = max(5, int(0.05 * n_samples))
    if min_samples is None:
        min_samples = min_cluster_size
    
    print("="*70)
    print("HDBSCAN CLUSTERING (Density-Based)")
    print("="*70)
    print(f"\nParameters:")
    print(f"  min_cluster_size: {min_cluster_size}")
    print(f"  min_samples: {min_samples}")
    
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples
    )
    
    labels = clusterer.fit_predict(X)
    
    # Count clusters and noise
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels[unique_labels >= 0])  # Exclude noise (-1)
    n_noise = (labels == -1).sum()
    
    print(f"\n[OK] Clustering complete:")
    print(f"   Number of clusters: {n_clusters}")
    print(f"   Noise points: {n_noise} ({n_noise/n_samples*100:.1f}%)")
    
    # Cluster sizes
    if n_clusters > 0:
        print(f"\n   Cluster sizes:")
        for label in sorted(unique_labels):
            if label >= 0:
                size = (labels == label).sum()
                print(f"     Cluster {label}: {size} points ({size/n_samples*100:.1f}%)")
    
    # DBCV score (Density-Based Cluster Validity)
    try:
        dbcv_score = hdbscan.validity.validity_index(X, labels)
        print(f"\n   DBCV Score: {dbcv_score:.4f}")
        print(f"   (Higher is better, range: -1 to 1)")
    except:
        dbcv_score = None
        print(f"\n   [WARNING] Could not compute DBCV score")
    
    return {
        'labels': labels,
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'dbcv_score': dbcv_score,
        'clusterer': clusterer
    }


def comprehensive_clustering_evaluation(X, labels):
    """
    Comprehensive evaluation using multiple metrics.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
    
    Returns:
        dict: Evaluation metrics
    """
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    # Remove noise points for some metrics
    valid_mask = labels >= 0
    if valid_mask.sum() < len(labels):
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]
    else:
        X_valid = X
        labels_valid = labels
    
    if len(np.unique(labels_valid)) < 2:
        print("[WARNING] Not enough clusters for evaluation")
        return None
    
    metrics = {}
    
    # Silhouette Score
    try:
        metrics['silhouette'] = silhouette_score(X_valid, labels_valid)
    except:
        metrics['silhouette'] = None
    
    # Calinski-Harabasz Index (Variance Ratio)
    try:
        metrics['calinski_harabasz'] = calinski_harabasz_score(X_valid, labels_valid)
    except:
        metrics['calinski_harabasz'] = None
    
    # Davies-Bouldin Index
    try:
        metrics['davies_bouldin'] = davies_bouldin_score(X_valid, labels_valid)
    except:
        metrics['davies_bouldin'] = None
    
    return metrics


if __name__ == "__main__":
    # Test
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
    
    # BIC selection
    bic_results = bic_driven_gmm_selection(X, k_range=range(2, 6))
    print(f"\nOptimal k: {bic_results['optimal_k']}")
    
    # HDBSCAN
    if HDBSCAN_AVAILABLE:
        hdb_results = hdbscan_clustering(X)
        if hdb_results:
            print(f"\nHDBSCAN clusters: {hdb_results['n_clusters']}")

