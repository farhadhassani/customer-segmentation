"""
Fairness & Compliance Checks
- Report segment rates and outcomes by sensitive groups
- Detect outcome proxies to prevent leakage
- Audit logging for compliance
"""

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')


def analyze_segment_fairness(df, cluster_labels, sensitive_attrs, outcome_col=None):
    """
    Analyze fairness: segment rates and outcomes by sensitive groups.
    
    Args:
        df: Customer DataFrame
        cluster_labels: Cluster assignments
        sensitive_attrs: List of sensitive attribute column names
        outcome_col: Optional outcome column for outcome fairness
    
    Returns:
        dict: Fairness analysis results
    """
    print("="*70)
    print("FAIRNESS ANALYSIS")
    print("="*70)
    
    results = {}
    
    for attr in sensitive_attrs:
        if attr not in df.columns:
            print(f"[WARNING] Sensitive attribute '{attr}' not found. Skipping.")
            continue
        
        print(f"\nAnalyzing: {attr}")
        
        # Create contingency table
        contingency = pd.crosstab(cluster_labels, df[attr], margins=True)
        print("\nSegment Distribution by Sensitive Attribute:")
        print(contingency)
        
        # Chi-square test for independence
        contingency_no_margins = pd.crosstab(cluster_labels, df[attr])
        chi2, p_value, dof, expected = chi2_contingency(contingency_no_margins)
        
        print(f"\nChi-square test:")
        print(f"  Chi2: {chi2:.4f}")
        print(f"  p-value: {p_value:.4f}")
        print(f"  Degrees of freedom: {dof}")
        
        if p_value < 0.05:
            print(f"  [ALERT] Significant association detected (p < 0.05)")
            print(f"          Segments are not independent of {attr}")
        else:
            print(f"  [OK] No significant association (p >= 0.05)")
        
        # Calculate segment rates by group
        segment_rates = pd.crosstab(df[attr], cluster_labels, normalize='index')
        print(f"\nSegment Rates by {attr}:")
        print(segment_rates)
        
        # Outcome fairness (if outcome available)
        if outcome_col and outcome_col in df.columns:
            print(f"\nOutcome Analysis by {attr} and Segment:")
            outcome_by_segment = df.groupby([attr, pd.Series(cluster_labels, name='segment')])[outcome_col].agg(['mean', 'count'])
            print(outcome_by_segment)
            
            # Check for disparate impact (4/5 rule)
            outcome_means = df.groupby([attr, pd.Series(cluster_labels, name='segment')])[outcome_col].mean().unstack()
            if len(outcome_means) >= 2:
                min_rate = outcome_means.min().min()
                max_rate = outcome_means.max().max()
                ratio = min_rate / max_rate if max_rate > 0 else 0
                
                print(f"\nDisparate Impact Ratio: {ratio:.4f}")
                if ratio < 0.8:
                    print(f"  [ALERT] Potential disparate impact (ratio < 0.8)")
                else:
                    print(f"  [OK] No disparate impact detected")
        
        results[attr] = {
            'contingency': contingency,
            'chi2': chi2,
            'p_value': p_value,
            'segment_rates': segment_rates
        }
    
    return results


def detect_outcome_proxies(df, cluster_labels, outcome_col, threshold=0.9):
    """
    Detect features that are outcome proxies (prevent leakage).
    
    Args:
        df: Feature DataFrame
        cluster_labels: Cluster assignments
        outcome_col: Outcome column
        threshold: Correlation threshold for proxy detection
    
    Returns:
        list: Features identified as outcome proxies
    """
    print("="*70)
    print("OUTCOME PROXY DETECTION")
    print("="*70)
    
    if outcome_col not in df.columns:
        print(f"[ERROR] Outcome column '{outcome_col}' not found.")
        return []
    
    # Calculate correlations
    correlations = df.corrwith(df[outcome_col]).abs().sort_values(ascending=False)
    
    # Identify proxies
    proxies = correlations[correlations > threshold].index.tolist()
    proxies = [p for p in proxies if p != outcome_col]  # Exclude outcome itself
    
    if proxies:
        print(f"\n[ALERT] Found {len(proxies)} potential outcome proxies (correlation > {threshold}):")
        for feat in proxies:
            corr = correlations[feat]
            print(f"  {feat:30s}: {corr:.4f}")
        print("\n[WARNING] These features should be excluded from clustering to prevent leakage.")
    else:
        print(f"\n[OK] No outcome proxies detected (all correlations <= {threshold})")
    
    return proxies


def create_audit_log(experiment_name, config, results, sensitive_attrs=None):
    """
    Create audit log for compliance.
    
    Args:
        experiment_name: Name of experiment
        config: Configuration dictionary
        results: Results dictionary
        sensitive_attrs: List of sensitive attributes used
    
    Returns:
        dict: Audit log entry
    """
    import datetime
    
    audit_entry = {
        'timestamp': datetime.datetime.now().isoformat(),
        'experiment_name': experiment_name,
        'config': config,
        'results_summary': {
            'n_clusters': results.get('n_clusters', None),
            'n_customers': results.get('n_customers', None),
            'silhouette_score': results.get('silhouette_score', None),
            'stability_ari': results.get('stability_ari', None)
        },
        'sensitive_attributes': sensitive_attrs or [],
        'features_used': config.get('features', []),
        'model_type': config.get('model_type', 'unknown'),
        'version': '1.0'
    }
    
    return audit_entry


def save_audit_log(audit_entry, filepath='audit_log.json'):
    """
    Save audit log to file.
    
    Args:
        audit_entry: Audit log entry
        filepath: Output file path
    """
    import json
    import os
    
    # Load existing log or create new
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            log = json.load(f)
    else:
        log = {'entries': []}
    
    # Append new entry
    log['entries'].append(audit_entry)
    
    # Save
    with open(filepath, 'w') as f:
        json.dump(log, f, indent=2)
    
    print(f"[OK] Audit log saved to {filepath}")


def compliance_checklist(df, cluster_labels, sensitive_attrs=None, outcome_col=None):
    """
    Run complete compliance checklist.
    
    Args:
        df: Customer DataFrame
        cluster_labels: Cluster assignments
        sensitive_attrs: Sensitive attributes
        outcome_col: Outcome column
    
    Returns:
        dict: Compliance report
    """
    print("="*70)
    print("COMPLIANCE CHECKLIST")
    print("="*70)
    
    checklist = {
        'fairness_analysis': None,
        'outcome_proxies': [],
        'passed': True,
        'warnings': []
    }
    
    # Fairness analysis
    if sensitive_attrs:
        checklist['fairness_analysis'] = analyze_segment_fairness(
            df, cluster_labels, sensitive_attrs, outcome_col
        )
        
        # Check for fairness issues
        for attr, result in checklist['fairness_analysis'].items():
            if result['p_value'] < 0.05:
                checklist['warnings'].append(
                    f"Significant association between segments and {attr}"
                )
                checklist['passed'] = False
    
    # Outcome proxy detection
    if outcome_col:
        proxies = detect_outcome_proxies(df, cluster_labels, outcome_col)
        checklist['outcome_proxies'] = proxies
        
        if proxies:
            checklist['warnings'].append(
                f"Found {len(proxies)} outcome proxies - potential leakage risk"
            )
            checklist['passed'] = False
    
    # Summary
    print("\n" + "="*70)
    print("COMPLIANCE SUMMARY")
    print("="*70)
    
    if checklist['passed']:
        print("\n[OK] Compliance check passed")
    else:
        print("\n[ALERT] Compliance issues detected:")
        for warning in checklist['warnings']:
            print(f"  - {warning}")
    
    return checklist


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'age': np.random.randint(18, 80, 1000),
        'income': np.random.normal(50000, 15000, 1000),
        'gender': np.random.choice(['M', 'F'], 1000),
        'outcome': np.random.binomial(1, 0.3, 1000)
    })
    
    # Simulate clusters
    from sklearn.cluster import KMeans
    clusters = KMeans(n_clusters=3, random_state=42).fit_predict(
        sample_data[['age', 'income']].values
    )
    
    # Compliance check
    checklist = compliance_checklist(
        sample_data, clusters,
        sensitive_attrs=['gender'],
        outcome_col='outcome'
    )

