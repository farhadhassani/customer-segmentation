"""
Cluster Analysis and Profiling
"""

import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import *


def profile_clusters(df, cluster_column, feature_columns):
    """
    Create detailed profiles for each cluster.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of column containing cluster labels
        feature_columns: List of feature columns to analyze
    
    Returns:
        DataFrame: Cluster profiles
    """
    print("\n" + "="*60)
    print("Cluster Profiling")
    print("="*60)
    
    profiles = []
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        
        profile = {'cluster': cluster_id}
        profile['size'] = len(cluster_data)
        profile['percentage'] = len(cluster_data) / len(df) * 100
        
        # Calculate statistics for each feature
        for feature in feature_columns:
            if feature in cluster_data.columns:
                profile[f'{feature}_mean'] = cluster_data[feature].mean()
                profile[f'{feature}_median'] = cluster_data[feature].median()
                profile[f'{feature}_std'] = cluster_data[feature].std()
        
        profiles.append(profile)
        
        print(f"\nCluster {cluster_id}:")
        print(f"  Size: {profile['size']:,} customers ({profile['percentage']:.1f}%)")
        print(f"  Key characteristics:")
        for feature in feature_columns[:5]:  # Show top 5 features
            if feature in cluster_data.columns:
                mean_val = cluster_data[feature].mean()
                print(f"    {feature}: {mean_val:.2f}")
    
    profiles_df = pd.DataFrame(profiles)
    
    return profiles_df


def compare_clusters(df, cluster_column, feature_columns):
    """
    Compare clusters across features.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of column containing cluster labels
        feature_columns: List of feature columns
    
    Returns:
        DataFrame: Comparison matrix
    """
    print("\n" + "="*60)
    print("Cluster Comparison")
    print("="*60)
    
    comparison = []
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        cluster_stats = {'cluster': cluster_id}
        
        for feature in feature_columns:
            if feature in cluster_data.columns:
                cluster_stats[feature] = cluster_data[feature].mean()
        
        comparison.append(cluster_stats)
    
    comparison_df = pd.DataFrame(comparison)
    comparison_df.set_index('cluster', inplace=True)
    
    print("\nCluster Comparison (Mean Values):")
    print(comparison_df.round(2))
    
    return comparison_df


def identify_segment_characteristics(df, cluster_column, feature_columns):
    """
    Identify key characteristics of each segment.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of column containing cluster labels
        feature_columns: List of feature columns
    
    Returns:
        dict: Segment characteristics
    """
    print("\n" + "="*60)
    print("Segment Characteristics")
    print("="*60)
    
    characteristics = {}
    
    # Calculate overall means for comparison
    overall_means = {}
    for feature in feature_columns:
        if feature in df.columns:
            overall_means[feature] = df[feature].mean()
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        
        segment_chars = []
        
        for feature in feature_columns:
            if feature in cluster_data.columns:
                cluster_mean = cluster_data[feature].mean()
                overall_mean = overall_means[feature]
                
                if cluster_mean > overall_mean * 1.2:
                    segment_chars.append(f"High {feature}")
                elif cluster_mean < overall_mean * 0.8:
                    segment_chars.append(f"Low {feature}")
        
        characteristics[cluster_id] = segment_chars
        
        print(f"\nCluster {cluster_id} characteristics:")
        for char in segment_chars[:5]:  # Top 5
            print(f"  - {char}")
    
    return characteristics


def main():
    """Main cluster analysis pipeline"""
    print("="*60)
    print("Customer Segmentation - Cluster Analysis")
    print("="*60)
    
    # Load segmented data
    results_path = os.path.join(RESULTS_DIR, "customer_segments_kmeans.csv")
    
    if not os.path.exists(results_path):
        print("[ERROR] Segmented data not found. Run clustering first:")
        print("  python src/clustering.py")
        return
    
    df = pd.read_csv(results_path)
    print(f"\n[OK] Loaded segmented data: {len(df):,} customers")
    
    # Get feature columns (exclude ID and cluster columns)
    exclude_cols = ['CustomerID', 'customer_id', 'kmeans_cluster', 'hierarchical_cluster']
    feature_columns = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
    
    print(f"\nAnalyzing {len(feature_columns)} features")
    
    # Profile clusters
    if 'kmeans_cluster' in df.columns:
        profiles = profile_clusters(df, 'kmeans_cluster', feature_columns)
        
        # Save profiles
        profiles_path = os.path.join(RESULTS_DIR, "cluster_profiles.csv")
        profiles.to_csv(profiles_path, index=False)
        print(f"\n[OK] Saved cluster profiles to {profiles_path}")
        
        # Compare clusters
        comparison = compare_clusters(df, 'kmeans_cluster', feature_columns)
        
        # Save comparison
        comparison_path = os.path.join(RESULTS_DIR, "cluster_comparison.csv")
        comparison.to_csv(comparison_path)
        print(f"[OK] Saved cluster comparison to {comparison_path}")
        
        # Identify characteristics
        characteristics = identify_segment_characteristics(df, 'kmeans_cluster', feature_columns)
        
        # Save characteristics
        import json
        # Convert keys to strings for JSON
        characteristics_str_keys = {str(k): v for k, v in characteristics.items()}
        chars_path = os.path.join(RESULTS_DIR, "segment_characteristics.json")
        with open(chars_path, 'w') as f:
            json.dump(characteristics_str_keys, f, indent=2)
        print(f"[OK] Saved segment characteristics to {chars_path}")
    
    print("\n" + "="*60)
    print("[OK] Cluster analysis complete!")
    print("="*60)


if __name__ == "__main__":
    main()

