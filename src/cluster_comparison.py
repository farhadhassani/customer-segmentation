"""
Cluster Comparison and Profiling
Compare clusters from different algorithms
"""

import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import *


def create_cluster_profiles(df, cluster_column, feature_columns):
    """
    Create detailed cluster profiles with mean and median statistics.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of cluster column
        feature_columns: List of feature columns
    
    Returns:
        DataFrame: Cluster profiles
    """
    print(f"\nCreating cluster profiles for {cluster_column}...")
    
    # Calculate statistics
    mean_stats = df.groupby(cluster_column)[feature_columns].mean()
    median_stats = df.groupby(cluster_column)[feature_columns].median()
    
    # Combine mean and median
    profiles = pd.concat([mean_stats, median_stats], axis=0)
    profiles.index = [f'Cluster_{i}_Mean' for i in mean_stats.index] + \
                     [f'Cluster_{i}_Median' for i in median_stats.index]
    profiles = profiles.T
    
    # Add cluster sizes
    cluster_sizes = df[cluster_column].value_counts().sort_index()
    print(f"\nCluster Sizes for {cluster_column}:")
    for cluster_id, size in cluster_sizes.items():
        print(f"  Cluster {cluster_id}: {size} customers ({size/len(df)*100:.1f}%)")
    
    return profiles, cluster_sizes


def compare_algorithms(df, cluster_columns, feature_columns, save_path=None):
    """
    Compare clusters from different algorithms.
    
    Args:
        df: DataFrame with multiple cluster columns
        cluster_columns: List of cluster column names
        feature_columns: List of feature columns to compare
        save_path: Path to save comparison CSV
    
    Returns:
        DataFrame: Comparison table
    """
    print("\n" + "="*60)
    print("Algorithm Comparison")
    print("="*60)
    
    comparison_data = []
    
    for cluster_col in cluster_columns:
        if cluster_col not in df.columns:
            continue
        
        profiles, sizes = create_cluster_profiles(df, cluster_col, feature_columns)
        
        # Add algorithm name to comparison
        for cluster_id in sorted(df[cluster_col].unique()):
            cluster_data = df[df[cluster_col] == cluster_id]
            
            row = {
                'Algorithm': cluster_col.replace('_cluster', '').replace('Labels', '').title(),
                'Cluster': cluster_id,
                'Size': len(cluster_data),
                'Percentage': len(cluster_data) / len(df) * 100
            }
            
            # Add feature means
            for feature in feature_columns:
                if feature in cluster_data.columns:
                    row[f'{feature}_mean'] = cluster_data[feature].mean()
                    row[f'{feature}_median'] = cluster_data[feature].median()
            
            comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    
    if save_path:
        comparison_df.to_csv(save_path, index=False)
        print(f"\n[OK] Saved comparison to {save_path}")
    
    return comparison_df


def generate_cluster_summary(df, cluster_column, feature_columns):
    """
    Generate human-readable cluster summary.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of cluster column
        feature_columns: List of feature columns
    
    Returns:
        dict: Cluster summaries
    """
    summaries = {}
    overall_means = {col: df[col].mean() for col in feature_columns if col in df.columns}
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        
        summary = {
            'size': len(cluster_data),
            'percentage': len(cluster_data) / len(df) * 100,
            'characteristics': {}
        }
        
        # Analyze each feature
        for feature in feature_columns:
            if feature not in cluster_data.columns:
                continue
            
            cluster_mean = cluster_data[feature].mean()
            overall_mean = overall_means.get(feature, 0)
            
            if cluster_mean > overall_mean * 1.2:
                summary['characteristics'][feature] = 'High'
            elif cluster_mean < overall_mean * 0.8:
                summary['characteristics'][feature] = 'Low'
            else:
                summary['characteristics'][feature] = 'Medium'
        
        summaries[cluster_id] = summary
    
    return summaries


if __name__ == "__main__":
    from src.data_loader import load_data
    
    # Load data
    df = load_data()
    
    # Example: Compare if cluster columns exist
    cluster_cols = [col for col in df.columns if 'cluster' in col.lower() or 'Labels' in col]
    if cluster_cols:
        feature_cols = [col for col in FEATURES_TO_INCLUDE if col in df.columns]
        comparison = compare_algorithms(df, cluster_cols, feature_cols)
        print("\nComparison Summary:")
        print(comparison.head(10))

