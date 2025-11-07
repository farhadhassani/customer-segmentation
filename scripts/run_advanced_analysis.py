"""
Advanced Analysis Pipeline with Expert-Level Upgrades
Implements all 5 surgical upgrades for scientific rigor
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_data
from src.clusterability import assess_clusterability, hopkins_statistic, plot_vat
from src.advanced_preprocessing import advanced_preprocessing_pipeline, compute_vif
from src.advanced_clustering import bic_driven_gmm_selection, hdbscan_clustering, comprehensive_clustering_evaluation
from src.stability_analysis import bootstrap_stability, seed_sensitivity, predictive_validity
from src.explainability import extract_decision_rules, find_cluster_medoids, shap_analysis
from src.config import ID_COLUMNS, RESULTS_DIR
import warnings
warnings.filterwarnings('ignore')


def main():
    print("="*70)
    print("ADVANCED CUSTOMER SEGMENTATION ANALYSIS")
    print("Expert-Level Upgrades for Scientific Rigor")
    print("="*70)
    
    # Step 1: Load Data
    print("\n[STEP 1/7] Loading Data...")
    df = load_data()
    
    # Prepare features
    feature_cols = [col for col in df.columns if col not in ID_COLUMNS]
    df_features = df[feature_cols].copy()
    
    print(f"\n[OK] Loaded {len(df):,} customers with {len(feature_cols)} features")
    
    # Step 2: Clusterability Assessment
    print("\n" + "="*70)
    print("[STEP 2/7] CLUSTERABILITY ASSESSMENT")
    print("="*70)
    
    # Initial assessment with raw features
    clusterability_result = assess_clusterability(df_features.values)
    
    if clusterability_result['hopkins_statistic'] >= 0.5:
        print("\n[WARNING] Weak cluster tendency detected!")
        print("   Proceeding with feature engineering to improve clusterability...")
    
    # VAT visualization
    print("\nGenerating VAT (Visual Assessment of Tendency) plot...")
    fig_vat, ax_vat = plot_vat(df_features.values, max_samples=500)
    vat_path = os.path.join(RESULTS_DIR, "vat_clusterability.png")
    fig_vat.savefig(vat_path, dpi=300, bbox_inches='tight')
    plt.close(fig_vat)
    print(f"[OK] Saved VAT plot to {vat_path}")
    
    # Step 3: Advanced Preprocessing
    print("\n" + "="*70)
    print("[STEP 3/7] ADVANCED FEATURE PREPROCESSING")
    print("="*70)
    
    X_processed, preprocessing_pipeline, feature_names = advanced_preprocessing_pipeline(
        df_features, 
        method='yeo-johnson',
        check_vif=True,
        add_ratios=True
    )
    
    # Re-assess clusterability after preprocessing
    print("\nRe-assessing clusterability after preprocessing...")
    clusterability_after = assess_clusterability(X_processed.values)
    
    # Step 4: BIC-Driven Model Selection
    print("\n" + "="*70)
    print("[STEP 4/7] BIC-DRIVEN MODEL SELECTION")
    print("="*70)
    
    bic_results = bic_driven_gmm_selection(
        X_processed.values,
        k_range=range(2, 11),
        covariance_type='full',
        random_state=42
    )
    
    optimal_k = bic_results['optimal_k']
    print(f"\n[OK] Optimal k = {optimal_k} (based on BIC)")
    
    # Step 5: Comprehensive Clustering
    print("\n" + "="*70)
    print("[STEP 5/7] COMPREHENSIVE CLUSTERING")
    print("="*70)
    
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    
    # K-Means with optimal k
    print("\n1. K-Means Clustering...")
    kmeans = KMeans(n_clusters=optimal_k, n_init=50, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_processed.values)
    
    # GMM with optimal k
    print("2. Gaussian Mixture Model...")
    gmm = GaussianMixture(n_components=optimal_k, covariance_type='full', random_state=42)
    gmm_labels = gmm.fit_predict(X_processed.values)
    
    # HDBSCAN
    print("3. HDBSCAN (Density-Based)...")
    hdb_results = hdbscan_clustering(X_processed.values)
    
    # Comprehensive evaluation
    print("\n4. Comprehensive Evaluation...")
    eval_kmeans = comprehensive_clustering_evaluation(X_processed.values, kmeans_labels)
    eval_gmm = comprehensive_clustering_evaluation(X_processed.values, gmm_labels)
    
    print("\nEvaluation Metrics:")
    print("\nK-Means:")
    for metric, value in eval_kmeans.items():
        if value is not None:
            print(f"  {metric:20s}: {value:.4f}")
    
    print("\nGMM:")
    for metric, value in eval_gmm.items():
        if value is not None:
            print(f"  {metric:20s}: {value:.4f}")
    
    if hdb_results:
        eval_hdb = comprehensive_clustering_evaluation(X_processed.values, hdb_results['labels'])
        print("\nHDBSCAN:")
        if eval_hdb:
            for metric, value in eval_hdb.items():
                if value is not None:
                    print(f"  {metric:20s}: {value:.4f}")
        print(f"  DBCV Score: {hdb_results['dbcv_score']:.4f}")
    
    # Use K-Means for further analysis (best interpretability)
    final_labels = kmeans_labels
    
    # Step 6: Stability & Robustness
    print("\n" + "="*70)
    print("[STEP 6/7] STABILITY & ROBUSTNESS ANALYSIS")
    print("="*70)
    
    # Bootstrap stability
    print("\n1. Bootstrap Stability...")
    bootstrap_results = bootstrap_stability(
        X_processed.values,
        final_labels,
        k=optimal_k,
        n_bootstraps=100,
        random_state=42
    )
    
    # Seed sensitivity
    print("\n2. Seed Sensitivity...")
    seed_results = seed_sensitivity(
        X_processed.values,
        k=optimal_k,
        n_seeds=50,
        random_state=42
    )
    
    # Predictive validity
    print("\n3. Predictive Validity...")
    pred_results = predictive_validity(
        X_processed.values,
        final_labels,
        test_size=0.3,
        random_state=42
    )
    
    # Step 7: Explainability
    print("\n" + "="*70)
    print("[STEP 7/7] SEGMENT EXPLAINABILITY")
    print("="*70)
    
    # Decision rules
    print("\n1. Extracting Decision Tree Rules...")
    rules_results = extract_decision_rules(
        X_processed,
        final_labels,
        feature_names=feature_names,
        max_depth=3,
        random_state=42
    )
    
    # Save tree visualization
    tree_path = os.path.join(RESULTS_DIR, "decision_tree_rules.png")
    rules_results['figure'].savefig(tree_path, dpi=300, bbox_inches='tight')
    plt.close(rules_results['figure'])
    print(f"[OK] Saved decision tree to {tree_path}")
    
    # Save rules to file
    rules_path = os.path.join(RESULTS_DIR, "decision_tree_rules.txt")
    with open(rules_path, 'w', encoding='utf-8') as f:
        f.write("DECISION TREE RULES FOR CLUSTER ASSIGNMENT\n")
        f.write("="*70 + "\n\n")
        f.write(rules_results['tree_rules'])
    print(f"[OK] Saved rules to {rules_path}")
    
    # Medoids
    print("\n2. Finding Cluster Medoids (Representative Customers)...")
    medoids_df = find_cluster_medoids(
        X_processed,
        final_labels,
        feature_names=feature_names
    )
    
    # Add original feature values
    medoids_with_original = df.iloc[medoids_df['Medoid_Index']].copy()
    medoids_with_original['Cluster'] = medoids_df['Cluster'].values
    medoids_path = os.path.join(RESULTS_DIR, "cluster_medoids.csv")
    medoids_with_original.to_csv(medoids_path, index=False)
    print(f"[OK] Saved medoids to {medoids_path}")
    
    # SHAP analysis
    print("\n3. SHAP Analysis...")
    shap_results = shap_analysis(
        X_processed,
        final_labels,
        feature_names=feature_names,
        sample_size=min(100, len(X_processed)),
        random_state=42
    )
    
    if shap_results:
        shap_path = os.path.join(RESULTS_DIR, "shap_summary.png")
        shap_results['figure'].savefig(shap_path, dpi=300, bbox_inches='tight')
        plt.close(shap_results['figure'])
        print(f"[OK] Saved SHAP plot to {shap_path}")
    
    # Final Summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE - SUMMARY")
    print("="*70)
    
    print(f"\n[OK] Clusterability:")
    print(f"   Hopkins Statistic: {clusterability_after['hopkins_statistic']:.4f}")
    print(f"   Status: {clusterability_after['status']} {clusterability_after['interpretation']}")
    
    print(f"\n[OK] Optimal Clusters: {optimal_k} (BIC-driven)")
    
    print(f"\n[OK] Stability:")
    print(f"   Bootstrap ARI: {bootstrap_results['mean_ari']:.4f} +/- {bootstrap_results['std_ari']:.4f}")
    print(f"   Seed Sensitivity CV: {seed_results['cv_silhouette']*100:.2f}%")
    print(f"   Predictive Accuracy: {pred_results['test_accuracy']:.4f}")
    
    print(f"\n[OK] Explainability:")
    print(f"   Decision rules extracted")
    print(f"   {optimal_k} medoids identified")
    if shap_results:
        print(f"   SHAP analysis complete")
    
    print(f"\n[OK] All results saved to: {RESULTS_DIR}")
    print("\n" + "="*70)
    print("[OK] ADVANCED ANALYSIS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()

