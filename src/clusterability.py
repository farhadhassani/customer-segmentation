"""
Clusterability Assessment: Hopkins Statistic and VAT/IVAT Visualization
Proves that clusters exist before attempting to find them
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')


def hopkins_statistic(X, m=0.1, random_state=42):
    """
    Compute Hopkins statistic to assess clusterability.
    
    Hopkins statistic measures the probability that a dataset is generated
    from a uniform random distribution.
    
    Interpretation:
    - H ≈ 0.5: No cluster structure (uniformly distributed)
    - H < 0.3: Strong cluster tendency
    - H > 0.7: Very strong cluster tendency
    
    Args:
        X: Feature matrix (n_samples, n_features)
        m: Fraction of samples to use (default 0.1 = 10%)
        random_state: Random seed
    
    Returns:
        float: Hopkins statistic (0-1)
    """
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    
    # Number of samples to use
    m = int(m * n_samples) if m < 1 else int(m)
    m = min(m, n_samples // 2)  # Ensure we don't use too many
    
    # Get min and max for each feature
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    
    # Generate m uniform random points in the feature space
    U = rng.uniform(mins, maxs, size=(m, n_features))
    
    # Fit nearest neighbors on original data
    nbrs = NearestNeighbors(n_neighbors=1).fit(X)
    
    # Distance from random points to nearest data point
    u_distances, _ = nbrs.kneighbors(U, return_distance=True)
    u_dist = u_distances.sum()
    
    # Distance from random data points to their nearest neighbor
    x_indices = rng.choice(n_samples, size=m, replace=False)
    x_distances, _ = nbrs.kneighbors(X[x_indices], n_neighbors=2, return_distance=True)
    x_dist = x_distances[:, 1].sum()  # Use 2nd nearest (1st is the point itself)
    
    # Hopkins statistic
    H = u_dist / (u_dist + x_dist) if (u_dist + x_dist) > 0 else 0.5
    
    return H


def assess_clusterability(X, m=0.1, random_state=42):
    """
    Comprehensive clusterability assessment.
    
    Args:
        X: Feature matrix
        m: Fraction for Hopkins statistic
        random_state: Random seed
    
    Returns:
        dict: Assessment results
    """
    print("="*70)
    print("CLUSTERABILITY ASSESSMENT")
    print("="*70)
    
    H = hopkins_statistic(X, m=m, random_state=random_state)
    
    print(f"\nHopkins Statistic: {H:.4f}")
    print("\nInterpretation:")
    if H < 0.3:
        interpretation = "Strong cluster tendency - Clustering is appropriate"
        status = "[OK]"
    elif H < 0.5:
        interpretation = "Moderate cluster tendency - Clustering may work"
        status = "[WARNING]"
    else:
        interpretation = "Weak cluster tendency - Consider feature engineering or different approach"
        status = "[ERROR]"
    
    print(f"  {status} {interpretation}")
    print(f"\n  H < 0.3: Strong tendency (good for clustering)")
    print(f"  0.3 <= H < 0.5: Moderate tendency")
    print(f"  H >= 0.5: Weak tendency (uniform distribution)")
    
    return {
        'hopkins_statistic': H,
        'interpretation': interpretation,
        'status': status,
        'recommendation': 'Proceed with clustering' if H < 0.5 else 'Consider feature engineering first'
    }


def plot_vat(X, max_samples=1000, random_state=42):
    """
    Visual Assessment of Tendency (VAT) plot.
    
    VAT reorders the distance matrix to reveal cluster structure visually.
    Dark blocks indicate potential clusters.
    
    Args:
        X: Feature matrix
        max_samples: Maximum samples to use (for performance)
        random_state: Random seed
    
    Returns:
        fig, ax: Matplotlib figure and axes
    """
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    # Subsample if too large
    if len(X) > max_samples:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(len(X), max_samples, replace=False)
        X = X[indices]
        print(f"[WARNING] Subsampled to {max_samples} samples for VAT visualization")
    
    # Compute pairwise distances
    print("\nComputing distance matrix for VAT...")
    distances = squareform(pdist(X, metric='euclidean'))
    
    # Reorder using Prim's algorithm (approximate)
    # Start with point farthest from centroid
    centroid = X.mean(axis=0)
    dist_to_centroid = np.linalg.norm(X - centroid, axis=1)
    start_idx = np.argmax(dist_to_centroid)
    
    # Greedy ordering
    n = len(X)
    ordered = [start_idx]
    remaining = set(range(n)) - {start_idx}
    
    while remaining:
        last = ordered[-1]
        # Find closest unvisited point
        min_dist = np.inf
        next_idx = None
        for idx in remaining:
            dist = distances[last, idx]
            if dist < min_dist:
                min_dist = dist
                next_idx = idx
        if next_idx is not None:
            ordered.append(next_idx)
            remaining.remove(next_idx)
        else:
            # Fallback: add any remaining
            ordered.append(remaining.pop())
    
    # Reorder distance matrix
    distances_ordered = distances[np.ix_(ordered, ordered)]
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(distances_ordered, cmap='viridis', aspect='auto')
    ax.set_title('Visual Assessment of Tendency (VAT)\nDark blocks indicate potential clusters', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Sample Index (Reordered)', fontsize=12)
    ax.set_ylabel('Sample Index (Reordered)', fontsize=12)
    plt.colorbar(im, ax=ax, label='Euclidean Distance')
    plt.tight_layout()
    
    return fig, ax


if __name__ == "__main__":
    # Test with sample data
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
    
    result = assess_clusterability(X)
    print(f"\nResult: {result}")

