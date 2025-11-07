"""
Complete Pipeline: EDA -> Clustering -> Analysis -> Visualization -> Insights
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_data
from src.eda import perform_eda
from src.clustering import main as run_clustering
from src.cluster_analysis import main as run_analysis
from src.visualize import main as run_visualize
from src.business_insights import main as run_insights
from src.config import ID_COLUMNS

if __name__ == "__main__":
    print("="*70)
    print("COMPLETE CUSTOMER SEGMENTATION PIPELINE")
    print("="*70)
    
    # Step 1: Load Data
    print("\n[STEP 1/6] Loading Data...")
    df = load_data()
    
    # Step 2: EDA
    print("\n[STEP 2/6] Exploratory Data Analysis...")
    df_eda = df.drop(columns=[col for col in df.columns if col in ID_COLUMNS], errors='ignore')
    perform_eda(df_eda)
    
    # Step 3: Clustering
    print("\n[STEP 3/6] Running Clustering Algorithms...")
    clustering_results = run_clustering()
    
    # Step 4: Cluster Analysis
    print("\n[STEP 4/6] Analyzing Clusters...")
    run_analysis()
    
    # Step 5: Visualizations
    print("\n[STEP 5/6] Generating Visualizations...")
    run_visualize()
    
    # Step 6: Business Insights
    print("\n[STEP 6/6] Generating Business Insights...")
    run_insights()
    
    print("\n" + "="*70)
    print("[OK] COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    print("="*70)
    print("\nAll results saved in the 'results/' directory")
    print("Check individual output files for detailed analysis.")

