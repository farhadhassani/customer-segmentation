"""
Run Exploratory Data Analysis
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_data
from src.eda import perform_eda
from src.config import ID_COLUMNS

if __name__ == "__main__":
    print("="*60)
    print("Exploratory Data Analysis Pipeline")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Remove ID columns for EDA
    df_eda = df.drop(columns=[col for col in df.columns if col in ID_COLUMNS], errors='ignore')
    
    # Perform EDA
    eda_results = perform_eda(df_eda)
    
    print("\n" + "="*60)
    print("[OK] EDA Complete!")
    print("="*60)
    print("\nCheck the 'results/' directory for visualizations.")

