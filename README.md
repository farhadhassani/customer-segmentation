# 🏦 Credit Card Customer Segmentation - AllLife Bank Case Study

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **professional-grade** unsupervised learning system for segmenting credit card customers into distinct groups based on spending patterns and interaction history. This implementation demonstrates best practices in customer segmentation for banking and financial services.

**Author**: [Farhad Hassani](https://github.com/farhadhassani)  
**Email**: farhadh202@gmail.com

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Algorithms](#-algorithms)
- [Results](#-results)
- [Business Insights](#-business-insights)
- [API Usage](#-api-usage)
- [Contributing](#-contributing)
- [License](#-license)

## 🎯 Overview

**Problem Statement**: AllLife Bank wants to focus on its credit card customer base. The Marketing team proposes personalized campaigns, and the Operations team wants to upgrade service delivery.

**Objective**: Identify different segments in the existing customer base based on:
- **Spending patterns**: Credit limit, number of cards
- **Past interactions**: Bank visits, online visits, calls made

**Solution**: This system uses advanced unsupervised learning algorithms to automatically segment customers into distinct groups, enabling:
- ✅ **Personalized Marketing**: Targeted campaigns for each customer segment
- ✅ **Product Optimization**: Tailored product offers per segment
- ✅ **Service Improvement**: Enhanced customer service delivery
- ✅ **Resource Allocation**: Better allocation of marketing and operational resources

## ✨ Features

### 🔬 Advanced Clustering Algorithms

1. **K-Means Clustering**
   - Fast, efficient partitioning
   - Optimal for large datasets
   - Best performance in our analysis

2. **Hierarchical Clustering**
   - Agglomerative clustering
   - Dendrogram visualization support
   - Good for understanding cluster hierarchy

3. **K-Medoids Clustering**
   - Robust to outliers (PAM algorithm)
   - Uses actual data points as centers
   - Better for noisy data

4. **Gaussian Mixture Model**
   - Probabilistic clustering
   - Soft assignments (probability-based)
   - AIC/BIC model selection

### 📊 Comprehensive Analysis

- **Exploratory Data Analysis (EDA)**
  - Distribution analysis
  - Correlation heatmaps
  - Skewness detection
  - Outlier identification

- **Cluster Evaluation**
  - Silhouette Score analysis
  - Elbow method (WCSS)
  - Davies-Bouldin Index
  - Automatic optimal cluster detection

- **Algorithm Comparison**
  - Side-by-side performance metrics
  - Best algorithm selection
  - Cluster stability analysis

### 📈 Rich Visualizations

- **Distribution Plots**: Histograms and boxplots for each feature
- **Correlation Heatmaps**: Feature relationships
- **PCA Visualization**: 2D cluster representation
- **Cluster Boxplots**: Feature distribution by segment
- **Cluster Comparison**: Heatmaps and radar charts
- **Cluster Sizes**: Bar and pie charts

### 💼 Business Intelligence

- **Segment Profiling**: Detailed characteristics per segment
- **Marketing Recommendations**: Actionable strategies
- **Value Analysis**: Revenue and cost estimates
- **Channel Preferences**: Digital vs branch analysis
- **Service Optimization**: Support cost analysis

## 📁 Dataset

### Credit Card Customer Data

**Source**: AllLife Bank Case Study - Unsupervised Learning

**Structure**:
- **655 customers** with complete records
- **7 columns** (2 ID columns + 5 features)
- **No missing values** - clean dataset ready for analysis

**Features**:
| Feature | Description | Range | Mean |
|---------|-------------|-------|------|
| `Avg_Credit_Limit` | Average credit limit | 3,000 - 200,000 | ~34,500 |
| `Total_Credit_Cards` | Number of credit cards | 1 - 10 | ~4.7 |
| `Total_visits_bank` | Physical bank visits | 0 - 5 | ~2.4 |
| `Total_visits_online` | Online portal visits | 0 - 15 | ~2.6 |
| `Total_calls_made` | Customer service calls | 0 - 10 | ~3.6 |

**Key Observations**:
- Right-skewed distribution for `Avg_Credit_Limit` and `Total_visits_online`
- Positive correlation: Credit limit ↔ Cards, Credit limit ↔ Online visits
- Negative correlation: Credit limit ↔ Calls, Channels are mutually exclusive

### Data Preprocessing

The system automatically:
1. ✅ Loads Excel or CSV files
2. ✅ Removes ID columns (`Sl_No`, `Customer Key`)
3. ✅ Handles duplicates (11 duplicates removed → 644 unique customers)
4. ✅ Detects and caps outliers using IQR method
5. ✅ Scales features using StandardScaler
6. ✅ Prepares data for clustering

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/customer-segmentation.git
cd customer-segmentation
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Required Packages**:
- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical computing
- `scikit-learn>=1.3.0` - Machine learning algorithms
- `scikit-learn-extra>=0.3.0` - K-Medoids clustering
- `matplotlib>=3.7.0` - Plotting
- `seaborn>=0.12.0` - Statistical visualizations
- `openpyxl>=3.1.0` - Excel file support
- `flask>=2.3.0` - API framework
- `joblib>=1.3.0` - Model persistence

### Step 3: Prepare Dataset

Place your `Credit Card Customer Data.xlsx` file in the `data/` directory.

**Note**: If you don't have the dataset, the system can generate synthetic data for testing.

## 📓 Jupyter Notebook

**Comprehensive Analysis Notebook**: `notebooks/Credit_Card_Customer_Segmentation_Analysis.ipynb`

This notebook demonstrates **deep understanding** of the problem through:
- ✅ Business problem analysis and context
- ✅ Statistical deep dive with interpretations
- ✅ Algorithm theory and selection rationale
- ✅ Cluster interpretation and business insights
- ✅ Actionable recommendations with rationale

**To run the notebook**:
```bash
jupyter notebook notebooks/Credit_Card_Customer_Segmentation_Analysis.ipynb
```

## 📚 Documentation

Comprehensive documentation is available in the [`docs/`](docs/) directory:

- **[Executive Summary](docs/EXECUTIVE_SUMMARY.md)** - High-level findings and recommendations
- **[Comprehensive Analysis Report](docs/COMPREHENSIVE_ANALYSIS_REPORT.md)** - Detailed analysis with all results
- **[Expert Upgrades](docs/EXPERT_UPGRADES.md)** - Advanced techniques implemented
- **[Advanced Features](docs/ADVANCED_FEATURES.md)** - Production-ready features
- **[Project Documentation](docs/)** - Setup guides and execution reports

See [`docs/README.md`](docs/README.md) for a complete list of available documentation.

## 🏃 Quick Start

### Option 1: Run Complete Pipeline

```bash
python scripts/run_complete_pipeline.py
```

This runs all steps:
1. Data loading and preprocessing
2. Exploratory Data Analysis (EDA)
3. Clustering (all 4 algorithms)
4. Cluster analysis
5. Visualizations
6. Business insights

### Option 2: Run Individual Steps

```bash
# Step 1: EDA
python scripts/run_eda.py

# Step 2: Clustering
python scripts/run_clustering.py

# Step 3: Analysis
python scripts/run_analysis.py

# Step 4: Visualizations
python scripts/run_visualize.py

# Step 5: Business Insights
python scripts/run_insights.py
```

### Option 3: Use Python API

```python
from src.data_loader import load_data, preprocess_data
from src.clustering import perform_kmeans_clustering

# Load and preprocess
df = load_data()
X_scaled, scaler, features = preprocess_data(df)

# Cluster
kmeans_model, labels, centers = perform_kmeans_clustering(X_scaled, n_clusters=3)
```

## 📂 Project Structure

```
customer-segmentation/
├── README.md                     # Main documentation
├── LICENSE                       # MIT License
├── CONTRIBUTING.md              # Contribution guidelines
├── AUTHORS.md                   # Author information
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
│
├── docs/                         # Documentation
│   ├── README.md                # Documentation index
│   ├── EXECUTIVE_SUMMARY.md
│   ├── COMPREHENSIVE_ANALYSIS_REPORT.md
│   ├── EXPERT_UPGRADES.md
│   └── [additional documentation]
│
├── scripts/                      # Run scripts
│   ├── run_complete_pipeline.py
│   ├── run_advanced_analysis.py
│   ├── run_eda.py
│   └── [other run scripts]
│
├── src/                          # Source code modules
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── clustering.py
│   └── [advanced modules]
│
├── notebooks/                    # Jupyter notebooks
│   └── Credit_Card_Customer_Segmentation_Analysis.ipynb
│
├── api/                          # Flask API
│   └── app.py
│
├── data/                         # Data directory
│   ├── Credit Card Customer Data.xlsx  # Dataset (not in repo)
│   └── README.md                # Dataset documentation
│
├── models/                      # Trained models (gitignored)
│   └── .gitkeep
│
└── results/                     # Analysis results (gitignored)
    └── .gitkeep
```

## 🔬 Algorithms

### Optimal Cluster Selection

The system uses multiple methods to determine optimal clusters:

1. **Elbow Method**: Within-Cluster Sum of Squares (WCSS)
2. **Silhouette Analysis**: Measures cluster separation
3. **Davies-Bouldin Index**: Lower is better
4. **AIC/BIC** (GMM): Model selection criteria

**Result**: Optimal k=2 or k=3 clusters (automatically determined)

### Algorithm Performance

Based on our analysis with the Credit Card Customer Data:

| Algorithm | Silhouette Score | Davies-Bouldin | Best For |
|-----------|-----------------|----------------|----------|
| **K-Means** | **0.2409** | 1.6708 | General use, large datasets |
| K-Medoids | 0.2185 | 1.8218 | Noisy data, outliers |
| Hierarchical | 0.2156 | 1.7603 | Understanding hierarchy |
| Gaussian Mixture | 0.2017 | 1.8591 | Probabilistic assignments |

**Winner**: K-Means provides the best cluster separation for this dataset.

## 📊 Results

### Cluster Profiles

**Cluster 0 - Premium Customers (34.8%)**:
- High credit limit (~$61,794)
- More credit cards (6.04)
- High online engagement (5.46 visits)
- Lower call volume (3.54 calls)

**Cluster 1 - Basic Customers (65.2%)**:
- Lower credit limit (~$16,529)
- Fewer credit cards (4.56)
- Low online engagement (1.65 visits)
- Higher call volume (4.61 calls)

### Key Insights

1. **Spending Pattern**: Clear separation between high and low credit limit customers
2. **Channel Preference**: High-value customers prefer digital channels
3. **Service Needs**: Lower-value customers require more support
4. **Growth Opportunity**: 65% of customers have lower credit limits - upsell potential

## 💼 Business Insights

### Marketing Recommendations

**For Premium Customers (Cluster 0)**:
- 🎯 **Premium Card Upgrades**: Offer high-reward cards
- 💳 **Additional Card Cross-Sell**: Travel, cashback, business cards
- 📱 **Digital-First Marketing**: Email, app notifications, social media
- 🎁 **Exclusive Benefits**: VIP services, concierge support

**For Basic Customers (Cluster 1)**:
- 📈 **Credit Limit Increase Campaigns**: Gradual limit increases
- 💰 **Low-Fee Card Options**: Emphasize affordability
- 🏦 **Branch-Based Campaigns**: In-person promotions
- 📞 **Proactive Support**: Reduce call volume through education

### Segment Value Analysis

| Segment | Size | Avg Credit Limit | Estimated Value | Strategy |
|---------|------|------------------|----------------|----------|
| Premium | 228 (35%) | $61,794 | $9,553 | Retention & Upsell |
| Basic | 427 (65%) | $16,529 | $2,684 | Growth & Conversion |

## 🔌 API Usage

### Start the API Server

```bash
python api/app.py
```

The API will be available at `http://localhost:5000`

### Predict Customer Segment

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Avg_Credit_Limit": 50000,
    "Total_Credit_Cards": 5,
    "Total_visits_bank": 2,
    "Total_visits_online": 8,
    "Total_calls_made": 2
  }'
```

**Response**:
```json
{
  "segment": 0,
  "segment_name": "Premium",
  "probability": 0.85,
  "recommendations": [
    "Premium Credit Card Upgrade",
    "Digital-First Marketing"
  ]
}
```

## 📈 Expected Output

After running the complete pipeline, you'll get:

### Files Generated

**Visualizations** (`results/`):
- `eda_distributions.png` - Feature distributions
- `eda_correlation_heatmap.png` - Correlation matrix
- `pca_clusters.png` - 2D cluster visualization
- `cluster_sizes.png` - Segment distribution
- `cluster_comparison_heatmap.png` - Algorithm comparison

**Data Files** (`results/`):
- `cluster_profiles.csv` - Detailed cluster statistics
- `cluster_comparison.csv` - Algorithm comparison
- `customer_segments_*.csv` - Segmented customer data
- `marketing_recommendations.json` - Business recommendations
- `segment_value_analysis.csv` - Value estimates

**Models** (`models/`):
- `kmeans_model.pkl` - Trained K-Means model
- `scaler.pkl` - Feature scaler
- Other algorithm models

## 🧪 Testing

### Generate Synthetic Data

```python
from src.generate_synthetic_data import generate_credit_card_customer_data

# Generate 655 customers matching real data structure
df = generate_credit_card_customer_data(655)
df.to_excel('data/Credit Card Customer Data.xlsx', index=False)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: AllLife Bank Case Study - Unsupervised Learning
- **Algorithms**: scikit-learn, scikit-learn-extra
- **Visualizations**: Matplotlib, Seaborn

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**⭐ If you find this project useful, please give it a star!**
