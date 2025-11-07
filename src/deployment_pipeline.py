"""
Deployment-Ready Scoring Pipeline with Drift Monitoring
- Package transformers + clusterer as Pipeline
- Monitor PSI/KL divergence for drift detection
- Auto-alert on significant changes
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def calculate_psi(expected, actual, bins=10):
    """
    Calculate Population Stability Index (PSI) for drift detection.
    
    PSI < 0.1: No significant change
    PSI 0.1-0.25: Minor change
    PSI > 0.25: Significant change
    
    Args:
        expected: Expected distribution (baseline)
        actual: Actual distribution (current)
        bins: Number of bins
    
    Returns:
        float: PSI value
    """
    # Create bins based on expected distribution
    breakpoints = np.linspace(expected.min(), expected.max(), bins + 1)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    # Calculate distributions
    expected_dist = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_dist = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    
    # Avoid division by zero
    expected_dist = np.clip(expected_dist, 1e-6, 1.0)
    actual_dist = np.clip(actual_dist, 1e-6, 1.0)
    
    # Calculate PSI
    psi = np.sum((actual_dist - expected_dist) * np.log(actual_dist / expected_dist))
    
    return psi


def calculate_kl_divergence(expected, actual, bins=10):
    """
    Calculate Kullback-Leibler divergence for drift detection.
    
    Args:
        expected: Expected distribution
        actual: Actual distribution
        bins: Number of bins
    
    Returns:
        float: KL divergence
    """
    breakpoints = np.linspace(expected.min(), expected.max(), bins + 1)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    expected_dist = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_dist = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    
    # Avoid zeros
    expected_dist = np.clip(expected_dist, 1e-6, 1.0)
    actual_dist = np.clip(actual_dist, 1e-6, 1.0)
    
    kl = np.sum(expected_dist * np.log(expected_dist / actual_dist))
    
    return kl


class SegmentationPipeline:
    """
    Deployment-ready segmentation pipeline with drift monitoring.
    """
    
    def __init__(self, preprocessor, clusterer, feature_names):
        """
        Initialize pipeline.
        
        Args:
            preprocessor: Preprocessing pipeline (scaler, etc.)
            clusterer: Clustering model
            feature_names: List of feature names
        """
        self.preprocessor = preprocessor
        self.clusterer = clusterer
        self.feature_names = feature_names
        self.baseline_data = None
        self.baseline_labels = None
        
    def fit(self, X, y=None):
        """Fit the pipeline."""
        X_processed = self.preprocessor.fit_transform(X)
        self.clusterer.fit(X_processed)
        
        # Store baseline for drift monitoring
        self.baseline_data = X_processed
        self.baseline_labels = self.clusterer.predict(X_processed)
        
        return self
    
    def predict(self, X):
        """Predict cluster assignments."""
        X_processed = self.preprocessor.transform(X)
        return self.clusterer.predict(X_processed)
    
    def predict_proba(self, X):
        """Predict cluster probabilities (if available)."""
        X_processed = self.preprocessor.transform(X)
        if hasattr(self.clusterer, 'predict_proba'):
            return self.clusterer.predict_proba(X_processed)
        else:
            # Return hard assignments as probabilities
            labels = self.predict(X)
            n_clusters = len(np.unique(self.baseline_labels))
            proba = np.zeros((len(X), n_clusters))
            proba[np.arange(len(X)), labels] = 1.0
            return proba
    
    def score_customer(self, customer_row):
        """
        Score a single customer and return segment + probabilities.
        
        Args:
            customer_row: Single customer row (dict or Series)
        
        Returns:
            dict: {'segment': int, 'probabilities': array, 'confidence': float}
        """
        if isinstance(customer_row, dict):
            customer_df = pd.DataFrame([customer_row])
        else:
            customer_df = pd.DataFrame([customer_row])
        
        # Ensure correct feature order
        customer_df = customer_df[self.feature_names]
        
        segment = self.predict(customer_df.values)[0]
        probabilities = self.predict_proba(customer_df.values)[0]
        confidence = probabilities.max()
        
        return {
            'segment': int(segment),
            'probabilities': probabilities.tolist(),
            'confidence': float(confidence)
        }
    
    def monitor_drift(self, X_current, psi_threshold=0.25, kl_threshold=1.0):
        """
        Monitor data drift using PSI and KL divergence.
        
        Args:
            X_current: Current data
            psi_threshold: PSI threshold for alert
            kl_threshold: KL threshold for alert
        
        Returns:
            dict: Drift monitoring results
        """
        if self.baseline_data is None:
            print("[ERROR] Pipeline not fitted. Cannot monitor drift.")
            return None
        
        print("="*70)
        print("DRIFT MONITORING")
        print("="*70)
        
        X_current_processed = self.preprocessor.transform(X_current)
        
        # Calculate drift metrics per feature
        drift_results = {}
        alerts = []
        
        for i, feat_name in enumerate(self.feature_names):
            baseline_feat = self.baseline_data[:, i]
            current_feat = X_current_processed[:, i]
            
            psi = calculate_psi(baseline_feat, current_feat)
            kl = calculate_kl_divergence(baseline_feat, current_feat)
            
            drift_results[feat_name] = {
                'psi': psi,
                'kl': kl,
                'psi_alert': psi > psi_threshold,
                'kl_alert': kl > kl_threshold
            }
            
            if psi > psi_threshold or kl > kl_threshold:
                alerts.append(feat_name)
        
        # Overall drift summary
        avg_psi = np.mean([r['psi'] for r in drift_results.values()])
        avg_kl = np.mean([r['kl'] for r in drift_results.values()])
        
        print(f"\nAverage PSI: {avg_psi:.4f}")
        print(f"Average KL:  {avg_kl:.4f}")
        
        if alerts:
            print(f"\n[ALERT] Drift detected in {len(alerts)} features:")
            for feat in alerts:
                psi = drift_results[feat]['psi']
                kl = drift_results[feat]['kl']
                print(f"  {feat:30s}: PSI={psi:.4f}, KL={kl:.4f}")
        else:
            print("\n[OK] No significant drift detected")
        
        # Cluster stability (ARI)
        current_labels = self.predict(X_current)
        ari = adjusted_rand_score(self.baseline_labels[:len(current_labels)], current_labels)
        
        print(f"\nCluster Stability (ARI): {ari:.4f}")
        if ari < 0.7:
            print("[ALERT] Cluster assignments have changed significantly!")
            alerts.append('cluster_assignments')
        
        return {
            'drift_results': drift_results,
            'avg_psi': avg_psi,
            'avg_kl': avg_kl,
            'alerts': alerts,
            'cluster_ari': ari,
            'has_drift': len(alerts) > 0
        }
    
    def save(self, filepath):
        """Save pipeline to disk."""
        joblib.dump(self, filepath)
        print(f"[OK] Pipeline saved to {filepath}")
    
    @staticmethod
    def load(filepath):
        """Load pipeline from disk."""
        return joblib.load(filepath)


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
    
    # Create pipeline
    preprocessor = StandardScaler()
    clusterer = KMeans(n_clusters=3, random_state=42)
    feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    
    pipeline = SegmentationPipeline(preprocessor, clusterer, feature_names)
    pipeline.fit(X)
    
    # Score a customer
    customer = {'Feature_0': 1.0, 'Feature_1': 2.0}
    result = pipeline.score_customer(customer)
    print(f"\nCustomer score: {result}")
    
    # Monitor drift
    X_new = X + np.random.normal(0, 0.1, X.shape)  # Slight drift
    drift = pipeline.monitor_drift(X_new)
    print(f"\nDrift detected: {drift['has_drift']}")

