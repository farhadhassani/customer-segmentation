"""
Visualizations for Customer Segmentation
Including radar charts, PCA plots, and pair plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.chdir(BASE_DIR)

from src.config import *

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_elbow_method(cluster_range, wcss, save_path=None):
    """Plot elbow method curve"""
    plt.figure(figsize=(10, 6))
    plt.plot(cluster_range, wcss, marker='o', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
    plt.title('Elbow Method for Optimal Cluster Selection', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_silhouette_scores(cluster_range, scores, save_path=None):
    """Plot silhouette scores"""
    plt.figure(figsize=(10, 6))
    plt.plot(cluster_range, scores, marker='o', linewidth=2, markersize=8, color='green')
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Silhouette Score', fontsize=12)
    plt.title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Highlight maximum
    max_idx = np.argmax(scores)
    plt.plot(cluster_range[max_idx], scores[max_idx], 'ro', markersize=12)
    plt.annotate(f'Optimal: k={cluster_range[max_idx]}', 
                xy=(cluster_range[max_idx], scores[max_idx]),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_cluster_boxplots(df, cluster_column, feature_columns, save_path=None):
    """
    Create boxplots for each feature grouped by cluster labels.
    
    Args:
        df: DataFrame with cluster labels
        cluster_column: Name of cluster column
        feature_columns: List of feature columns
        save_path: Path to save plot
    """
    print("\nCreating cluster boxplots...")
    
    n_features = len(feature_columns)
    fig, axes = plt.subplots(1, n_features, figsize=(5*n_features, 6))
    if n_features == 1:
        axes = [axes]
    
    for idx, feature in enumerate(feature_columns):
        if feature not in df.columns:
            continue
        
        # Prepare data for boxplot
        data_for_plot = []
        labels_for_plot = []
        for cluster_id in sorted(df[cluster_column].unique()):
            cluster_data = df[df[cluster_column] == cluster_id][feature]
            data_for_plot.append(cluster_data.values)
            labels_for_plot.append(f'Cluster {cluster_id}')
        
        # Create boxplot
        bp = axes[idx].boxplot(data_for_plot, labels=labels_for_plot, patch_artist=True)
        
        # Color boxes
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels_for_plot)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[idx].set_title(f'{feature}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel(feature, fontsize=10)
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Feature Distribution by {cluster_column}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   [OK] Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_pca_clusters(X, labels, feature_names, save_path=None):
    """Plot clusters in 2D using PCA"""
    print("\nCreating PCA visualization...")
    
    # Reduce to 2D using PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X.values if hasattr(X, 'values') else X)
    
    # Create DataFrame
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['cluster'] = labels
    
    # Plot
    plt.figure(figsize=(12, 8))
    unique_clusters = sorted(pca_df['cluster'].unique())
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
    
    for i, cluster_id in enumerate(unique_clusters):
        cluster_data = pca_df[pca_df['cluster'] == cluster_id]
        plt.scatter(cluster_data['PC1'], cluster_data['PC2'], 
                   label=f'Cluster {cluster_id}', 
                   alpha=0.6, s=50, c=[colors[i]])
    
    plt.xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
    plt.ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
    plt.title('Customer Segments - PCA Visualization', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_radar_chart(cluster_profiles, feature_columns, save_path=None):
    """Create radar chart for cluster profiles"""
    try:
        from math import pi
        
        # Prepare data
        num_features = len(feature_columns)
        angles = [n / float(num_features) * 2 * pi for n in range(num_features)]
        angles += angles[:1]  # Complete the circle
        
        fig, axes = plt.subplots(1, len(cluster_profiles), figsize=(6*len(cluster_profiles), 6), 
                                subplot_kw=dict(projection='polar'))
        
        if len(cluster_profiles) == 1:
            axes = [axes]
        
        for idx, (cluster_id, profile) in enumerate(cluster_profiles.items()):
            values = []
            for feature in feature_columns:
                mean_col = f'{feature}_mean'
                if mean_col in profile:
                    values.append(profile[mean_col])
                else:
                    values.append(0)
            values += values[:1]  # Complete the circle
            
            axes[idx].plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster_id}')
            axes[idx].fill(angles, values, alpha=0.25)
            axes[idx].set_xticks(angles[:-1])
            axes[idx].set_xticklabels(feature_columns[:num_features], fontsize=8)
            axes[idx].set_title(f'Cluster {cluster_id} Profile', fontsize=12, fontweight='bold', pad=20)
            axes[idx].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[OK] Saved plot to {save_path}")
        else:
            plt.show()
        plt.close()
    except Exception as e:
        print(f"[WARNING] Could not create radar chart: {e}")


def plot_cluster_comparison(comparison_df, save_path=None):
    """Plot cluster comparison heatmap"""
    plt.figure(figsize=(12, 8))
    sns.heatmap(comparison_df.T, annot=True, fmt='.2f', cmap='YlOrRd', 
                cbar_kws={'label': 'Mean Value'})
    plt.title('Cluster Comparison Heatmap', fontsize=14, fontweight='bold')
    plt.xlabel('Cluster', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_cluster_sizes(df, cluster_column, save_path=None):
    """Plot cluster size distribution"""
    cluster_sizes = df[cluster_column].value_counts().sort_index()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    axes[0].bar(cluster_sizes.index, cluster_sizes.values, color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Cluster', fontsize=12)
    axes[0].set_ylabel('Number of Customers', fontsize=12)
    axes[0].set_title('Cluster Sizes', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    for i, (cluster, size) in enumerate(cluster_sizes.items()):
        axes[0].text(cluster, size, f'{size:,}', ha='center', va='bottom', fontweight='bold')
    
    # Pie chart
    axes[1].pie(cluster_sizes.values, labels=[f'Cluster {i}' for i in cluster_sizes.index],
               autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Cluster Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def main():
    """Main visualization pipeline"""
    print("="*60)
    print("Customer Segmentation - Visualization")
    print("="*60)
    
    # Load segmented data
    results_path = os.path.join(RESULTS_DIR, "customer_segments_kmeans.csv")
    
    if not os.path.exists(results_path):
        print("[ERROR] Segmented data not found. Run clustering first:")
        print("  python src/clustering.py")
        return
    
    df = pd.read_csv(results_path)
    print(f"\n[OK] Loaded segmented data: {len(df):,} customers")
    
    # Get feature columns
    exclude_cols = ['CustomerID', 'customer_id', 'kmeans_cluster', 'hierarchical_cluster']
    feature_columns = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    if 'kmeans_cluster' in df.columns:
        # Cluster sizes
        plot_cluster_sizes(df, 'kmeans_cluster', 
                          os.path.join(RESULTS_DIR, "cluster_sizes.png"))
        
        # Load original scaled data for PCA
        from src.data_loader import load_data, preprocess_data
        try:
            df_orig = load_data()
            X_scaled, _, _ = preprocess_data(df_orig, features=feature_columns)
            # Align indices
            X_scaled = X_scaled.iloc[:len(df)]
            plot_pca_clusters(X_scaled, df['kmeans_cluster'].values, feature_columns,
                            os.path.join(RESULTS_DIR, "pca_clusters.png"))
        except:
            print("[WARNING] Could not create PCA plot")
        
        # Cluster comparison
        from src.cluster_analysis import compare_clusters
        comparison = compare_clusters(df, 'kmeans_cluster', feature_columns)
        plot_cluster_comparison(comparison, 
                               os.path.join(RESULTS_DIR, "cluster_comparison_heatmap.png"))
        
        # Radar charts
        from src.cluster_analysis import profile_clusters
        profiles = profile_clusters(df, 'kmeans_cluster', feature_columns)
        cluster_profiles = {}
        for _, row in profiles.iterrows():
            cluster_id = int(row['cluster'])
            cluster_profiles[cluster_id] = row.to_dict()
        
        if len(feature_columns) <= 8:  # Radar charts work best with fewer features
            plot_radar_chart(cluster_profiles, feature_columns[:8],
                            os.path.join(RESULTS_DIR, "cluster_radar_charts.png"))
    
    print("\n" + "="*60)
    print("[OK] Visualization complete!")
    print(f"All plots saved to {RESULTS_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()

