"""
Exploratory Data Analysis for Credit Card Customer Data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import *


def perform_eda(df, output_dir=None):
    """
    Perform comprehensive Exploratory Data Analysis.
    
    Args:
        df: Input DataFrame
        output_dir: Directory to save plots. If None, uses RESULTS_DIR.
    """
    if output_dir is None:
        output_dir = RESULTS_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("Exploratory Data Analysis")
    print("="*60)
    
    # Basic Info
    print("\n1. Dataset Overview:")
    print(f"   Shape: {df.shape}")
    print(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    # Check for missing values
    print("\n2. Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   [OK] No missing values")
    else:
        for col, count in missing[missing > 0].items():
            print(f"   {col}: {count} ({count/len(df)*100:.2f}%)")
    
    # Unique values
    print("\n3. Unique Values per Column:")
    for col in df.columns:
        print(f"   {col}: {df[col].nunique()}")
    
    # Summary Statistics
    print("\n4. Summary Statistics:")
    print(df.describe().T)
    
    # Check for duplicates
    print("\n5. Duplicate Rows:")
    duplicates = df.duplicated().sum()
    print(f"   Total duplicates: {duplicates}")
    if duplicates > 0:
        print(f"   Duplicate percentage: {duplicates/len(df)*100:.2f}%")
        print("\n   Sample duplicate rows:")
        print(df[df.duplicated()].head())
    
    # Skewness Analysis
    print("\n6. Skewness Analysis:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        skew = df[col].skew()
        skew_type = "Right" if skew > 0.5 else "Left" if skew < -0.5 else "Normal"
        print(f"   {col}: {skew:.2f} ({skew_type} skewed)")
    
    # Correlation Analysis
    print("\n7. Correlation Matrix:")
    corr_matrix = df[numeric_cols].corr()
    print(corr_matrix.round(2))
    
    # Visualizations
    print("\n8. Generating Visualizations...")
    
    # Distribution and Boxplots
    n_cols = len(numeric_cols)
    fig, axes = plt.subplots(n_cols, 2, figsize=(15, 4*n_cols))
    if n_cols == 1:
        axes = axes.reshape(1, -1)
    
    for idx, col in enumerate(numeric_cols):
        # Histogram
        axes[idx, 0].hist(df[col].dropna(), bins=20, edgecolor='black', alpha=0.7)
        axes[idx, 0].set_title(f'{col} - Distribution')
        axes[idx, 0].set_xlabel(col)
        axes[idx, 0].set_ylabel('Count')
        axes[idx, 0].grid(False)
        
        # Boxplot
        box_plot = axes[idx, 1].boxplot(df[col].dropna(), vert=True, patch_artist=True)
        box_plot['boxes'][0].set_facecolor('lightblue')
        axes[idx, 1].set_title(f'{col} - Boxplot')
        axes[idx, 1].set_ylabel(col)
        axes[idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_distributions.png'), dpi=300, bbox_inches='tight')
    print(f"   [OK] Saved: eda_distributions.png")
    plt.close()
    
    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_correlation_heatmap.png'), dpi=300, bbox_inches='tight')
    print(f"   [OK] Saved: eda_correlation_heatmap.png")
    plt.close()
    
    # Pairwise relationships (if not too many columns)
    if len(numeric_cols) <= 5:
        fig = sns.pairplot(df[numeric_cols], diag_kind='kde', plot_kws={'alpha': 0.6})
        fig.fig.suptitle('Pairwise Relationships', y=1.02, fontsize=16)
        plt.savefig(os.path.join(output_dir, 'eda_pairplot.png'), dpi=300, bbox_inches='tight')
        print(f"   [OK] Saved: eda_pairplot.png")
        plt.close()
    
    print("\n[OK] EDA Complete!")
    return {
        'shape': df.shape,
        'missing_values': missing.to_dict(),
        'duplicates': duplicates,
        'skewness': {col: df[col].skew() for col in numeric_cols},
        'correlation': corr_matrix.to_dict()
    }


if __name__ == "__main__":
    from src.data_loader import load_data
    df = load_data()
    # Remove ID columns for EDA
    df_eda = df.drop(columns=[col for col in df.columns if col in ID_COLUMNS], errors='ignore')
    perform_eda(df_eda)

