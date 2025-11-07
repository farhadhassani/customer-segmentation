"""
Cluster Stability and Robustness Analysis
- Bootstrap stability
- Seed sensitivity
- Predictive validity
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, jaccard_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


def bootstrap_stability(X, labels_base, k, n_bootstraps=100, frac=0.8, random_state=42):
    """
    Assess cluster stability using bootstrap resampling.
    
    Args:
        X: Feature matrix
        labels_base: Reference cluster labels
        k: Number of clusters
        n_bootstraps: Number of bootstrap samples
        frac: Fraction of data to use in each bootstrap
        random_state: Random seed
    
    Returns:
        dict: Stability metrics
    """
    print("="*70)
    print("BOOTSTRAP STABILITY ANALYSIS")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    rng = np.random.default_rng(random_state)
    
    # Get base clustering
    if labels_base is None:
        kmeans_base = KMeans(n_clusters=k, n_init=50, random_state=random_state)
        labels_base = kmeans_base.fit_predict(X)
    
    aris = []
    jaccards = []
    
    print(f"\nRunning {n_bootstraps} bootstrap iterations...")
    
    for b in range(n_bootstraps):
        # Bootstrap sample
        n_samples = int(frac * len(X))
        bootstrap_indices = rng.choice(len(X), n_samples, replace=True)
        X_bootstrap = X[bootstrap_indices]
        labels_bootstrap_base = labels_base[bootstrap_indices]
        
        # Recluster on bootstrap sample
        kmeans_bootstrap = KMeans(
            n_clusters=k,
            n_init=20,
            random_state=rng.integers(0, 2**31)
        )
        labels_bootstrap = kmeans_bootstrap.fit_predict(X_bootstrap)
        
        # Compute similarity metrics
        ari = adjusted_rand_score(labels_bootstrap_base, labels_bootstrap)
        aris.append(ari)
        
        # Jaccard (requires same label mapping, approximate)
        try:
            jaccard = jaccard_score(labels_bootstrap_base, labels_bootstrap, average='macro')
            jaccards.append(jaccard)
        except:
            pass
        
        if (b + 1) % 20 == 0:
            print(f"  Completed {b + 1}/{n_bootstraps} iterations...")
    
    mean_ari = np.mean(aris)
    std_ari = np.std(aris)
    mean_jaccard = np.mean(jaccards) if jaccards else None
    
    print(f"\n[OK] Bootstrap Stability Results:")
    print(f"   Adjusted Rand Index (ARI):")
    print(f"     Mean: {mean_ari:.4f}")
    print(f"     Std:  {std_ari:.4f}")
    print(f"     Range: [{np.min(aris):.4f}, {np.max(aris):.4f}]")
    
    if mean_jaccard is not None:
        print(f"\n   Jaccard Score:")
        print(f"     Mean: {mean_jaccard:.4f}")
    
    # Interpretation
    if mean_ari > 0.7:
        stability = "High"
        status = "[OK]"
    elif mean_ari > 0.5:
        stability = "Moderate"
        status = "[WARNING]"
    else:
        stability = "Low"
        status = "[ERROR]"
    
    print(f"\n   {status} Stability: {stability}")
    print(f"   (ARI > 0.7: High, 0.5-0.7: Moderate, <0.5: Low)")
    
    return {
        'mean_ari': mean_ari,
        'std_ari': std_ari,
        'mean_jaccard': mean_jaccard,
        'all_aris': aris,
        'stability': stability
    }


def seed_sensitivity(X, k, n_seeds=50, random_state=42):
    """
    Assess sensitivity to random seed initialization.
    
    Args:
        X: Feature matrix
        k: Number of clusters
        n_seeds: Number of different seeds to test
        random_state: Base random seed
    
    Returns:
        dict: Sensitivity metrics
    """
    print("="*70)
    print("SEED SENSITIVITY ANALYSIS")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, 2**31, size=n_seeds)
    
    silhouette_scores = []
    aris = []
    
    # Reference clustering
    kmeans_ref = KMeans(n_clusters=k, n_init=50, random_state=random_state)
    labels_ref = kmeans_ref.fit_predict(X)
    
    print(f"\nTesting {n_seeds} different random seeds...")
    
    for i, seed in enumerate(seeds):
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = kmeans.fit_predict(X)
        
        # Silhouette score
        sil = silhouette_score(X, labels)
        silhouette_scores.append(sil)
        
        # ARI with reference
        ari = adjusted_rand_score(labels_ref, labels)
        aris.append(ari)
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{n_seeds} seeds...")
    
    mean_sil = np.mean(silhouette_scores)
    std_sil = np.std(silhouette_scores)
    mean_ari = np.mean(aris)
    std_ari = np.std(aris)
    
    print(f"\n[OK] Seed Sensitivity Results:")
    print(f"   Silhouette Score:")
    print(f"     Mean: {mean_sil:.4f}")
    print(f"     Std:  {std_sil:.4f}")
    print(f"     CV:   {std_sil/mean_sil*100:.2f}%")
    print(f"     Range: [{np.min(silhouette_scores):.4f}, {np.max(silhouette_scores):.4f}]")
    
    print(f"\n   Adjusted Rand Index (vs reference):")
    print(f"     Mean: {mean_ari:.4f}")
    print(f"     Std:  {std_ari:.4f}")
    
    # Interpretation
    cv_sil = std_sil / mean_sil if mean_sil > 0 else 0
    if cv_sil < 0.05:
        sensitivity = "Low (robust)"
        status = "[OK]"
    elif cv_sil < 0.1:
        sensitivity = "Moderate"
        status = "[WARNING]"
    else:
        sensitivity = "High (unstable)"
        status = "[ERROR]"
    
    print(f"\n   {status} Sensitivity: {sensitivity}")
    
    return {
        'mean_silhouette': mean_sil,
        'std_silhouette': std_sil,
        'cv_silhouette': cv_sil,
        'mean_ari': mean_ari,
        'std_ari': std_ari,
        'sensitivity': sensitivity,
        'all_silhouettes': silhouette_scores,
        'all_aris': aris
    }


def predictive_validity(X, labels, test_size=0.3, random_state=42):
    """
    Assess predictive validity by training a classifier.
    
    High accuracy indicates clusters are reproducible and meaningful.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        test_size: Fraction for test set
        random_state: Random seed
    
    Returns:
        dict: Predictive validity metrics
    """
    print("="*70)
    print("PREDICTIVE VALIDITY ANALYSIS")
    print("="*70)
    
    X = np.asarray(X)
    if hasattr(X, 'values'):
        X = X.values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Train classifier
    print("\nTraining Random Forest classifier to predict cluster labels...")
    clf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    # Predictions
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)
    
    # Accuracy
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    
    # Feature importance
    feature_importance = clf.feature_importances_
    
    print(f"\n[OK] Predictive Validity Results:")
    print(f"   Training Accuracy: {train_acc:.4f}")
    print(f"   Test Accuracy:     {test_acc:.4f}")
    
    # Interpretation
    if test_acc > 0.9:
        validity = "High (clusters are highly predictable)"
        status = "[OK]"
    elif test_acc > 0.7:
        validity = "Moderate (clusters are reasonably predictable)"
        status = "[WARNING]"
    else:
        validity = "Low (clusters may not be well-separated)"
        status = "[ERROR]"
    
    print(f"\n   {status} Validity: {validity}")
    
    return {
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'feature_importance': feature_importance,
        'validity': validity,
        'classifier': clf
    }


if __name__ == "__main__":
    # Test
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=200, centers=3, random_state=42)
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)
    
    # Bootstrap
    bootstrap_results = bootstrap_stability(X, labels, k=3, n_bootstraps=50)
    
    # Seed sensitivity
    seed_results = seed_sensitivity(X, k=3, n_seeds=20)
    
    # Predictive validity
    pred_results = predictive_validity(X, labels)

