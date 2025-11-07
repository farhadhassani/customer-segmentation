# Advanced Segmentation Features

This document describes all advanced features implemented for production-ready customer segmentation.

## Overview

The advanced features transform the segmentation system from a basic clustering exercise into a **production-ready, business-validated, compliance-aware** solution.

---

## 1. Time-Aware Segmentation

**Module**: `src/time_aware_segmentation.py`

**Purpose**: Don't freeze customers in time - capture lifecycle shifts and behavioral changes.

### Features:
- **Rolling Window Features** (6-12 months):
  - Recency: Days since last transaction
  - Frequency: Transactions per month
  - Monetary: Rolling mean/std of spend
  - Volatility: Rolling standard deviation
  
- **Trend Features** (3-month deltas):
  - Spend trend (↑/↓)
  - Utilization trend (↑/↓)
  - Trend direction (up/stable/down)
  - Trend magnitude (normalized)

### Usage:
```python
from src.time_aware_segmentation import create_time_aware_features

# Requires transaction history with dates
features = create_time_aware_features(
    transactions_df,
    date_col='transaction_date',
    spend_col='amount',
    utilization_col='credit_utilization',
    window_months=6
)

# Monthly re-scoring
from src.time_aware_segmentation import monthly_rescore
updated_segments = monthly_rescore(customers_df, model, feature_cols)
```

**Business Value**: Segments adapt to customer lifecycle changes (e.g., student → professional → family).

---

## 2. MCC-Based Personas

**Module**: `src/mcc_personas.py`

**Purpose**: Turn raw transactions into actionable "spend themes" using Merchant Category Codes.

### Features:
- **MCC Aggregation**: Aggregate spend by MCC category
- **Normalization**: Convert to proportions (row-normalize)
- **NMF Topic Modeling**: Extract 8-15 spend themes (e.g., "Travel-heavy", "Groceries-centric")
- **Intensity Features**: Total spend, transaction count, MCC diversity

### Usage:
```python
from src.mcc_personas import create_mcc_persona_features

# Requires transactions with MCC codes
persona_features, theme_names = create_mcc_persona_features(
    transactions_df,
    customer_col='customer_id',
    mcc_col='merchant_category_code',
    amount_col='amount',
    n_themes=10
)

# Themes can be used as features for clustering
# Example themes: "Travel-heavy", "Groceries-centric", "Entertainment-focused"
```

**Business Value**: More actionable than raw totals. "Travel-heavy" segment → travel rewards card offer.

---

## 3. Weighted Clustering by Economic Value

**Module**: `src/weighted_clustering.py`

**Purpose**: Make segments reflect business impact by weighting high-value customers.

### Features:
- **Revenue/CLV Weighting**: Weight customers by net revenue or CLV proxy
- **Weighted K-Means**: Replicate samples proportionally to weights
- **Weighted GMM**: Support for probabilistic clustering with weights

### Usage:
```python
from src.weighted_clustering import calculate_customer_weights, weighted_kmeans

# Calculate weights
weights = calculate_customer_weights(
    df,
    revenue_col='net_revenue',  # or clv_col='customer_lifetime_value'
    default_weight=1.0
)

# Weighted clustering
model, labels = weighted_kmeans(
    X_scaled,
    n_clusters=optimal_k,
    weights=weights,
    random_state=42
)
```

**Business Value**: High-value customers have more influence on cluster centers, ensuring segments reflect business priorities.

---

## 4. RFM Baseline Comparison

**Module**: `src/rfm_baseline.py`

**Purpose**: Prove ML clusters beat traditional RFM segmentation.

### Features:
- **RFM Calculation**: Recency, Frequency, Monetary scores (1-5 scale)
- **RFM Segments**: High Value, At Risk, Lost, Low Value
- **Performance Comparison**: Compare AUC/PR on downstream tasks

### Usage:
```python
from src.rfm_baseline import calculate_rfm, compare_rfm_vs_ml

# Calculate RFM
rfm = calculate_rfm(
    transactions_df,
    customer_col='customer_id',
    date_col='date',
    amount_col='amount'
)

# Compare with ML clusters
comparison = compare_rfm_vs_ml(
    rfm['RFM_Segment'],
    ml_cluster_labels,
    outcome_col=churn_labels  # or offer_response, etc.
)

# Uplift: ML AUC - RFM AUC
print(f"Uplift: {comparison['uplift']:.4f}")
```

**Business Value**: Quantifies improvement over traditional methods. If ML doesn't beat RFM, revisit features/k.

---

## 5. External Validity via Downstream Tasks

**Module**: `src/external_validity.py`

**Purpose**: Validate segments by using them as features in prediction tasks.

### Features:
- **Baseline Model**: Train without cluster labels
- **Enhanced Model**: Train with cluster labels as features
- **Delta Metrics**: AUC/AP improvement
- **Feature Importance**: Cluster contribution to predictions

### Usage:
```python
from src.external_validity import validate_segments_downstream

# Validate on churn prediction
result = validate_segments_downstream(
    X_features,
    churn_labels,
    cluster_labels,
    task_name='churn'
)

# Delta AUC > 0.05: Significant improvement ✅
# Delta AUC 0.01-0.05: Marginal improvement ⚠️
# Delta AUC < 0.01: No improvement ❌

# Multiple tasks
tasks = {
    'churn': churn_labels,
    'delinquency': delinquency_labels,
    'offer_response': response_labels
}
results = validate_multiple_tasks(X, cluster_labels, tasks)
```

**Business Value**: Segments that improve prediction are business-valid. If no improvement, segments may be noise.

---

## 6. Uplift/CATE Analysis

**Module**: `src/uplift_analysis.py`

**Purpose**: Estimate heterogeneous treatment effects per segment before marketing activation.

### Features:
- **T-Learner**: Two separate models (treated/control)
- **X-Learner**: More robust to treatment imbalance
- **Segment-Level Uplift**: Uplift estimates per cluster
- **Pre-Activation Validation**: Sanity check before deployment

### Usage:
```python
from src.uplift_analysis import validate_uplift_before_activation

# Estimate uplift per segment
result = validate_uplift_before_activation(
    X_features,
    treatment_indicator,  # 0/1
    outcome_variable,      # e.g., conversion, revenue
    cluster_labels,
    min_uplift_threshold=0.05
)

# High-uplift segments can be targeted
print(f"Actionable segments: {result['actionable_segments']}")
```

**Business Value**: If Segment A shows higher uplift for fee-waiver offer than Segment B, you have a real targeting lever.

---

## 7. Missing Data Handling

**Module**: `src/missing_data_handling.py`

**Purpose**: Avoid silent bias from missing data patterns.

### Features:
- **Iterative Imputation**: Random Forest-based imputation
- **Missingness Indicators**: `is_null` flags for key features
- **Pattern Analysis**: Detect correlated missingness

### Usage:
```python
from src.missing_data_handling import iterative_imputation, create_missingness_indicators

# Analyze missing patterns
from src.missing_data_handling import analyze_missing_patterns
patterns = analyze_missing_patterns(df, key_features=['income', 'credit_limit'])

# Impute with indicators
df_imputed, imputer = iterative_imputation(
    df,
    feature_cols=['income', 'credit_limit', 'utilization'],
    add_indicators=True,  # Creates income_is_null, etc.
    random_state=42
)
```

**Business Value**: Captures patterns like "low engagement partly due to incomplete KYC" (missing income → is_null flag).

---

## 8. Deployment Pipeline & Drift Monitoring

**Module**: `src/deployment_pipeline.py`

**Purpose**: Production-ready scoring with automatic drift detection.

### Features:
- **Scoring Pipeline**: `score_customer(row) -> segment, probabilities`
- **PSI Monitoring**: Population Stability Index for feature drift
- **KL Divergence**: Kullback-Leibler divergence for distribution shifts
- **Cluster Stability**: ARI vs. last month's labels
- **Auto-Alerts**: Alert when drift > threshold

### Usage:
```python
from src.deployment_pipeline import SegmentationPipeline

# Create pipeline
pipeline = SegmentationPipeline(preprocessor, clusterer, feature_names)
pipeline.fit(X_train)

# Score a customer
customer_data = {'feature1': 1.0, 'feature2': 2.0, ...}
result = pipeline.score_customer(customer_data)
# Returns: {'segment': 2, 'probabilities': [...], 'confidence': 0.85}

# Monthly drift monitoring
drift_results = pipeline.monitor_drift(X_current_month, psi_threshold=0.25)
if drift_results['has_drift']:
    print(f"ALERT: Drift detected in {drift_results['alerts']}")

# Save/load
pipeline.save('models/segmentation_pipeline.pkl')
pipeline = SegmentationPipeline.load('models/segmentation_pipeline.pkl')
```

**Business Value**: Ensures segments remain valid over time. Auto-alerts when retraining needed.

---

## 9. Fairness & Compliance Checks

**Module**: `src/fairness_compliance.py`

**Purpose**: Practical guardrails for bias and compliance.

### Features:
- **Fairness Analysis**: Segment rates by sensitive groups (gender, age, etc.)
- **Chi-Square Tests**: Detect associations between segments and sensitive attributes
- **Disparate Impact**: 4/5 rule check
- **Outcome Proxy Detection**: Prevent leakage (e.g., charge-off date)
- **Audit Logging**: Version tracking for compliance

### Usage:
```python
from src.fairness_compliance import compliance_checklist, detect_outcome_proxies

# Complete compliance check
checklist = compliance_checklist(
    df,
    cluster_labels,
    sensitive_attrs=['gender', 'age_group', 'race'],
    outcome_col='default_flag'
)

# Detect outcome proxies (prevent leakage)
proxies = detect_outcome_proxies(
    df,
    cluster_labels,
    outcome_col='default_flag',
    threshold=0.9
)
# Returns: ['charge_off_date', 'delinquency_flag'] - exclude these!

# Audit logging
from src.fairness_compliance import create_audit_log, save_audit_log
audit_entry = create_audit_log(
    experiment_name='Q1_2024_Segmentation',
    config={'n_clusters': 5, 'model_type': 'KMeans'},
    results={'silhouette_score': 0.52, 'n_customers': 10000},
    sensitive_attrs=['gender', 'age']
)
save_audit_log(audit_entry, 'audit_log.json')
```

**Business Value**: Prevents biased targeting, ensures regulatory compliance, enables audit trails.

---

## Integration: Complete Pipeline

**Script**: `run_advanced_segmentation.py`

Runs all features in sequence:

```bash
python run_advanced_segmentation.py
```

This executes:
1. Data loading
2. Missing data handling
3. Feature engineering
4. Weighted clustering
5. RFM comparison
6. External validity
7. Deployment pipeline creation
8. Drift monitoring
9. Fairness checks

---

## Dependencies

New packages added to `requirements.txt`:
- `scikit-uplift>=0.1.0` - For uplift modeling
- `econml>=0.14.0` - For CATE estimation (T-Learner, X-Learner)

Install with:
```bash
pip install scikit-uplift econml
```

---

## Best Practices

1. **Time-Aware**: Re-score monthly with rolling features
2. **MCC Personas**: Use if transaction data with MCC codes available
3. **Weighted Clustering**: Always weight by economic value in production
4. **RFM Baseline**: Always compare against RFM to prove value
5. **External Validity**: Validate on at least 2 downstream tasks
6. **Uplift Check**: Run before activating marketing campaigns
7. **Missing Data**: Always add missingness indicators
8. **Drift Monitoring**: Monitor monthly, retrain if PSI > 0.25
9. **Fairness**: Check before production, log all experiments

---

## Production Deployment Checklist

- [ ] Missing data handled with indicators
- [ ] Features validated (no outcome proxies)
- [ ] Weighted clustering by economic value
- [ ] RFM baseline comparison shows uplift
- [ ] External validity: Delta AUC > 0.05 on downstream tasks
- [ ] Uplift analysis: Segments show heterogeneous treatment effects
- [ ] Deployment pipeline saved and tested
- [ ] Drift monitoring configured (monthly)
- [ ] Fairness check passed (no significant associations)
- [ ] Audit log created
- [ ] Segment rules extracted (decision trees)
- [ ] Medoids identified (representative customers)

---

**Status**: ✅ All 9 advanced features implemented and tested

