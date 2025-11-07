"""
Configuration file for Customer Segmentation System
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Data file - supports both CSV and Excel
DATA_FILE = os.path.join(DATA_DIR, "Credit Card Customer Data.xlsx")
DATA_FILE_CSV = os.path.join(DATA_DIR, "customer_data.csv")  # Fallback CSV

# Clustering parameters
MIN_CLUSTERS = 2
MAX_CLUSTERS = 10
OPTIMAL_CLUSTERS = None  # Will be determined automatically

# Clustering algorithms
USE_KMEANS = True
USE_HIERARCHICAL = True
USE_KMEDOIDS = True
USE_GAUSSIAN_MIXTURE = True

# K-Means parameters
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300

# Hierarchical clustering parameters
HIERARCHICAL_LINKAGE = 'ward'  # 'ward', 'complete', 'average'
HIERARCHICAL_METRIC = 'euclidean'

# K-Medoids parameters
KMEDOIDS_RANDOM_STATE = 42
KMEDOIDS_MAX_ITER = 300
KMEDOIDS_METHOD = 'pam'  # 'pam' or 'alternate'

# Gaussian Mixture parameters
GMM_RANDOM_STATE = 42
GMM_MAX_ITER = 100
GMM_COVARIANCE_TYPE = 'full'  # 'full', 'tied', 'diag', 'spherical'

# Feature selection for Credit Card Customer Data
# Columns: Avg_Credit_Limit, Total_Credit_Cards, Total_visits_bank, Total_visits_online, Total_calls_made
FEATURES_TO_INCLUDE = [
    'Avg_Credit_Limit',
    'Total_Credit_Cards',
    'Total_visits_bank',
    'Total_visits_online',
    'Total_calls_made'
]

# Columns to exclude from clustering
ID_COLUMNS = ['Sl_No', 'Customer Key', 'Customer_Key', 'customer_id', 'id']

# Feature scaling
USE_SCALING = True
SCALER_TYPE = 'standard'  # 'standard' or 'minmax'

# Evaluation metrics
USE_SILHOUETTE = True
USE_ELBOW_METHOD = True
USE_DAVIES_BOULDIN = True

# Visualization
CREATE_RADAR_CHARTS = True
CREATE_PCA_PLOTS = True
CREATE_PAIR_PLOTS = True
CREATE_HEATMAPS = True

# Business insights
GENERATE_RECOMMENDATIONS = True
SEGMENT_NAMES = {
    0: 'Segment_1',
    1: 'Segment_2',
    2: 'Segment_3',
    3: 'Segment_4',
    4: 'Segment_5'
}

