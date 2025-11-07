"""
Clustering algorithms for Customer Segmentation
Supports: K-Means, Hierarchical, K-Medoids, and Gaussian Mixture Model
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False
    print("[WARNING] scikit-learn-extra not installed. KMedoids will be disabled.")
    print("Install with: pip install scikit-learn-extra")
import joblib
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import *
from src.data_loader import load_data, preprocess_data


def calculate_elbow_method(X, max_clusters=10):
    """
    Calculate within-cluster sum of squares for elbow method.
    
    Args:
        X: Feature matrix
        max_clusters: Maximum number of clusters to test
    
    Returns:
        tuple: (cluster_range, wcss_scores)
    """
    print("\nCalculating Elbow Method...")
    wcss = []
    cluster_range = range(MIN_CLUSTERS, min(max_clusters + 1, len(X)))
    
    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT)
        kmeans.fit(X.values if hasattr(X, 'values') else X)
        wcss.append(kmeans.inertia_)
        print(f"  k={k}: WCSS={wcss[-1]:.2f}")
    
    print("[OK] Elbow method calculation complete")
    return list(cluster_range), wcss


def calculate_silhouette_scores(X, max_clusters=10):
    """
    Calculate silhouette scores for different cluster numbers.
    
    Args:
        X: Feature matrix
        max_clusters: Maximum number of clusters to test
    
    Returns:
        tuple: (cluster_range, silhouette_scores)
    """
    print("\nCalculating Silhouette Scores...")
    silhouette_scores = []
    cluster_range = range(MIN_CLUSTERS, min(max_clusters + 1, len(X)))
    
    X_np = X.values if hasattr(X, 'values') else X
    
    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT)
        labels = kmeans.fit_predict(X_np)
        score = silhouette_score(X_np, labels)
        silhouette_scores.append(score)
        print(f"  k={k}: Silhouette Score={score:.4f}")
    
    print("[OK] Silhouette score calculation complete")
    return list(cluster_range), silhouette_scores


def find_optimal_clusters(X, method='silhouette'):
    """
    Find optimal number of clusters.
    
    Args:
        X: Feature matrix
        method: 'silhouette' or 'elbow'
    
    Returns:
        int: Optimal number of clusters
    """
    if method == 'silhouette':
        cluster_range, scores = calculate_silhouette_scores(X)
        optimal_k = cluster_range[np.argmax(scores)]
        print(f"\n[OK] Optimal clusters (silhouette): {optimal_k}")
        return optimal_k
    else:
        cluster_range, wcss = calculate_elbow_method(X)
        # Use kneedle to find elbow point
        try:
            from kneed import KneeLocator
            kl = KneeLocator(cluster_range, wcss, curve="convex", direction="decreasing")
            optimal_k = kl.elbow
            if optimal_k is None:
                optimal_k = 5  # Default
            print(f"\n[OK] Optimal clusters (elbow method): {optimal_k}")
            return optimal_k
        except ImportError:
            # Fallback: find point with largest decrease
            differences = np.diff(wcss)
            optimal_k = cluster_range[np.argmin(differences) + 1]
            print(f"\n[OK] Optimal clusters (fallback): {optimal_k}")
            return optimal_k


def perform_kmeans_clustering(X, n_clusters=None):
    """
    Perform K-Means clustering.
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters. If None, finds optimal.
    
    Returns:
        tuple: (kmeans_model, labels, cluster_centers)
    """
    print("\n" + "="*60)
    print("K-Means Clustering")
    print("="*60)
    
    if n_clusters is None:
        n_clusters = find_optimal_clusters(X, method='silhouette')
    
    print(f"\nClustering into {n_clusters} segments...")
    
    X_np = X.values if hasattr(X, 'values') else X
    
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=KMEANS_RANDOM_STATE,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER
    )
    
    labels = kmeans.fit_predict(X_np)
    cluster_centers = kmeans.cluster_centers_
    
    # Evaluate
    silhouette = silhouette_score(X_np, labels)
    davies_bouldin = davies_bouldin_score(X_np, labels)
    
    print(f"[OK] K-Means clustering complete")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"  Cluster sizes: {np.bincount(labels)}")
    
    return kmeans, labels, cluster_centers


def perform_hierarchical_clustering(X, n_clusters=None):
    """
    Perform Hierarchical (Agglomerative) Clustering.
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters. If None, finds optimal.
    
    Returns:
        tuple: (model, labels)
    """
    print("\n" + "="*60)
    print("Hierarchical Clustering")
    print("="*60)
    
    if n_clusters is None:
        n_clusters = find_optimal_clusters(X, method='silhouette')
    
    print(f"\nClustering into {n_clusters} segments...")
    
    X_np = X.values if hasattr(X, 'values') else X
    
    hierarchical = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=HIERARCHICAL_LINKAGE,
        metric=HIERARCHICAL_METRIC
    )
    
    labels = hierarchical.fit_predict(X_np)
    
    # Evaluate
    silhouette = silhouette_score(X_np, labels)
    davies_bouldin = davies_bouldin_score(X_np, labels)
    
    print(f"[OK] Hierarchical clustering complete")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"  Cluster sizes: {np.bincount(labels)}")
    
    return hierarchical, labels


def perform_kmedoids_clustering(X, n_clusters=None):
    """
    Perform K-Medoids clustering (more robust to outliers than K-Means).
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters. If None, finds optimal.
    
    Returns:
        tuple: (model, labels, medoids)
    """
    if not KMEDOIDS_AVAILABLE:
        print("[WARNING] KMedoids not available. Install scikit-learn-extra")
        return None, None, None
    
    print("\n" + "="*60)
    print("K-Medoids Clustering")
    print("="*60)
    
    if n_clusters is None:
        n_clusters = find_optimal_clusters(X, method='silhouette')
    
    print(f"\nClustering into {n_clusters} segments...")
    
    X_np = X.values if hasattr(X, 'values') else X
    
    kmedoids = KMedoids(
        n_clusters=n_clusters,
        random_state=KMEDOIDS_RANDOM_STATE,
        max_iter=KMEDOIDS_MAX_ITER,
        method=KMEDOIDS_METHOD
    )
    
    labels = kmedoids.fit_predict(X_np)
    medoids = kmedoids.cluster_centers_
    
    # Evaluate
    silhouette = silhouette_score(X_np, labels)
    davies_bouldin = davies_bouldin_score(X_np, labels)
    
    print(f"[OK] K-Medoids clustering complete")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"  Cluster sizes: {np.bincount(labels)}")
    
    return kmedoids, labels, medoids


def perform_gaussian_mixture_clustering(X, n_clusters=None):
    """
    Perform Gaussian Mixture Model clustering (probabilistic clustering).
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters. If None, finds optimal.
    
    Returns:
        tuple: (model, labels, probabilities)
    """
    print("\n" + "="*60)
    print("Gaussian Mixture Model Clustering")
    print("="*60)
    
    if n_clusters is None:
        n_clusters = find_optimal_clusters(X, method='silhouette')
    
    print(f"\nClustering into {n_clusters} segments...")
    
    X_np = X.values if hasattr(X, 'values') else X
    
    gmm = GaussianMixture(
        n_components=n_clusters,
        random_state=GMM_RANDOM_STATE,
        max_iter=GMM_MAX_ITER,
        covariance_type=GMM_COVARIANCE_TYPE
    )
    
    labels = gmm.fit_predict(X_np)
    probabilities = gmm.predict_proba(X_np)
    
    # Evaluate
    silhouette = silhouette_score(X_np, labels)
    davies_bouldin = davies_bouldin_score(X_np, labels)
    aic = gmm.aic(X_np)
    bic = gmm.bic(X_np)
    
    print(f"[OK] Gaussian Mixture Model clustering complete")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"  AIC: {aic:.2f}")
    print(f"  BIC: {bic:.2f}")
    print(f"  Cluster sizes: {np.bincount(labels)}")
    
    return gmm, labels, probabilities


def main():
    """Main clustering pipeline"""
    print("="*60)
    print("Customer Segmentation - Clustering Pipeline")
    print("="*60)
    
    # Load data
    try:
        df = load_data()
    except FileNotFoundError:
        print("\n[WARNING] Dataset not found. Generating synthetic data...")
        from src.generate_synthetic_data import generate_synthetic_customers
        df = generate_synthetic_customers(1000)
        # Save for future use
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(DATA_FILE, index=False)
        print(f"[OK] Saved synthetic data to {DATA_FILE}")
    
    # Optional: Check clusterability first
    try:
        from src.clusterability import assess_clusterability
        print("\n" + "="*60)
        print("Pre-clustering: Clusterability Assessment")
        print("="*60)
        feature_cols = [col for col in df.columns if col not in ID_COLUMNS]
        df_features = df[feature_cols].copy()
        clusterability = assess_clusterability(df_features.values)
        if clusterability['hopkins_statistic'] >= 0.5:
            print("\n[WARNING] Consider using advanced preprocessing (run_advanced_analysis.py)")
    except ImportError:
        pass  # Skip if clusterability module not available
    
    # Preprocess data
    X_scaled, scaler, feature_names = preprocess_data(
        df,
        features=FEATURES_TO_INCLUDE,
        scale=USE_SCALING,
        scaler_type=SCALER_TYPE
    )
    
    # Perform clustering
    results = {}
    algorithm_scores = {}  # Track performance for comparison
    
    if USE_KMEANS:
        kmeans_model, kmeans_labels, kmeans_centers = perform_kmeans_clustering(X_scaled)
        silhouette = silhouette_score(X_scaled.values if hasattr(X_scaled, 'values') else X_scaled, kmeans_labels)
        results['kmeans'] = {
            'model': kmeans_model,
            'labels': kmeans_labels,
            'centers': kmeans_centers
        }
        algorithm_scores['K-Means'] = silhouette
        
        # Save model
        os.makedirs(MODELS_DIR, exist_ok=True)
        model_path = os.path.join(MODELS_DIR, "kmeans_model.pkl")
        joblib.dump(kmeans_model, model_path)
        print(f"\n[OK] Saved K-Means model to {model_path}")
    
    if USE_HIERARCHICAL:
        hierarchical_model, hierarchical_labels = perform_hierarchical_clustering(X_scaled)
        silhouette = silhouette_score(X_scaled.values if hasattr(X_scaled, 'values') else X_scaled, hierarchical_labels)
        results['hierarchical'] = {
            'model': hierarchical_model,
            'labels': hierarchical_labels
        }
        algorithm_scores['Hierarchical'] = silhouette
        
        # Save model
        model_path = os.path.join(MODELS_DIR, "hierarchical_model.pkl")
        joblib.dump(hierarchical_model, model_path)
        print(f"\n[OK] Saved Hierarchical model to {model_path}")
    
    if USE_KMEDOIDS and KMEDOIDS_AVAILABLE:
        kmedoids_model, kmedoids_labels, kmedoids_medoids = perform_kmedoids_clustering(X_scaled)
        if kmedoids_model is not None:
            silhouette = silhouette_score(X_scaled.values if hasattr(X_scaled, 'values') else X_scaled, kmedoids_labels)
            results['kmedoids'] = {
                'model': kmedoids_model,
                'labels': kmedoids_labels,
                'medoids': kmedoids_medoids
            }
            algorithm_scores['K-Medoids'] = silhouette
            
            # Save model
            model_path = os.path.join(MODELS_DIR, "kmedoids_model.pkl")
            joblib.dump(kmedoids_model, model_path)
            print(f"\n[OK] Saved K-Medoids model to {model_path}")
    
    if USE_GAUSSIAN_MIXTURE:
        gmm_model, gmm_labels, gmm_probs = perform_gaussian_mixture_clustering(X_scaled)
        silhouette = silhouette_score(X_scaled.values if hasattr(X_scaled, 'values') else X_scaled, gmm_labels)
        results['gmm'] = {
            'model': gmm_model,
            'labels': gmm_labels,
            'probabilities': gmm_probs
        }
        algorithm_scores['Gaussian Mixture'] = silhouette
        
        # Save model
        model_path = os.path.join(MODELS_DIR, "gmm_model.pkl")
        joblib.dump(gmm_model, model_path)
        print(f"\n[OK] Saved GMM model to {model_path}")
    
    # Save scaler
    if scaler:
        os.makedirs(MODELS_DIR, exist_ok=True)
        scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        print(f"[OK] Saved scaler to {scaler_path}")
    
    # Print algorithm comparison
    if algorithm_scores:
        print("\n" + "="*60)
        print("Algorithm Comparison (Silhouette Scores)")
        print("="*60)
        sorted_scores = sorted(algorithm_scores.items(), key=lambda x: x[1], reverse=True)
        for alg_name, score in sorted_scores:
            print(f"  {alg_name}: {score:.4f}")
        best_algorithm = sorted_scores[0][0]
        print(f"\n[OK] Best algorithm: {best_algorithm} (Silhouette: {sorted_scores[0][1]:.4f})")
    
    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Add cluster labels to original dataframe
    if 'kmeans' in results:
        df['kmeans_cluster'] = results['kmeans']['labels']
        results_path = os.path.join(RESULTS_DIR, "customer_segments_kmeans.csv")
        df.to_csv(results_path, index=False)
        print(f"[OK] Saved K-Means segments to {results_path}")
    
    if 'hierarchical' in results:
        df['hierarchical_cluster'] = results['hierarchical']['labels']
        results_path = os.path.join(RESULTS_DIR, "customer_segments_hierarchical.csv")
        df.to_csv(results_path, index=False)
        print(f"[OK] Saved Hierarchical segments to {results_path}")
    
    if 'kmedoids' in results:
        df['kmedoids_cluster'] = results['kmedoids']['labels']
        results_path = os.path.join(RESULTS_DIR, "customer_segments_kmedoids.csv")
        df.to_csv(results_path, index=False)
        print(f"[OK] Saved K-Medoids segments to {results_path}")
    
    if 'gmm' in results:
        df['gmm_cluster'] = results['gmm']['labels']
        results_path = os.path.join(RESULTS_DIR, "customer_segments_gmm.csv")
        df.to_csv(results_path, index=False)
        print(f"[OK] Saved GMM segments to {results_path}")
    
    print("\n" + "="*60)
    print("[OK] Clustering pipeline complete!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Analyze clusters: python src/cluster_analysis.py")
    print("  2. Visualize segments: python src/visualize.py")
    print("  3. Generate insights: python src/business_insights.py")
    
    return results


if __name__ == "__main__":
    main()

