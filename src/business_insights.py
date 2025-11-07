"""
Business Insights and Recommendations for Customer Segments
"""

import pandas as pd
import numpy as np
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.chdir(BASE_DIR)

from src.config import *


def generate_segment_names(df, cluster_column, feature_columns):
    """
    Generate descriptive names for segments based on characteristics.
    
    Args:
        df: DataFrame with clusters
        cluster_column: Cluster column name
        feature_columns: Feature columns
    
    Returns:
        dict: Mapping of cluster_id to segment name
    """
    segment_names = {}
    overall_means = {col: df[col].mean() for col in feature_columns if col in df.columns}
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        
        characteristics = []
        
        # Credit Card specific characteristics
        if 'Avg_Credit_Limit' in cluster_data.columns:
            if cluster_data['Avg_Credit_Limit'].mean() > overall_means['Avg_Credit_Limit'] * 1.3:
                characteristics.append('Premium')
            elif cluster_data['Avg_Credit_Limit'].mean() < overall_means['Avg_Credit_Limit'] * 0.7:
                characteristics.append('Basic')
        
        if 'Total_Credit_Cards' in cluster_data.columns:
            if cluster_data['Total_Credit_Cards'].mean() > overall_means['Total_Credit_Cards'] * 1.2:
                characteristics.append('Multi-Card')
            elif cluster_data['Total_Credit_Cards'].mean() < 2:
                characteristics.append('Single-Card')
        
        # Channel preference
        if 'Total_visits_online' in cluster_data.columns and 'Total_visits_bank' in cluster_data.columns:
            online_ratio = cluster_data['Total_visits_online'].mean() / (cluster_data['Total_visits_bank'].mean() + 1)
            if online_ratio > 3:
                characteristics.append('Digital-First')
            elif cluster_data['Total_visits_bank'].mean() > cluster_data['Total_visits_online'].mean() * 2:
                characteristics.append('Branch-Loyal')
        
        # Service interaction level
        if 'Total_calls_made' in cluster_data.columns:
            if cluster_data['Total_calls_made'].mean() > overall_means['Total_calls_made'] * 1.5:
                characteristics.append('High-Touch')
            elif cluster_data['Total_calls_made'].mean() < overall_means['Total_calls_made'] * 0.5:
                characteristics.append('Self-Service')
        
        if not characteristics:
            segment_names[cluster_id] = f'Segment_{cluster_id}'
        else:
            segment_names[cluster_id] = '-'.join(characteristics[:3])  # Max 3 characteristics
    
    return segment_names


def generate_marketing_recommendations(df, cluster_column, feature_columns):
    """
    Generate marketing recommendations for each segment.
    
    Args:
        df: DataFrame with clusters
        cluster_column: Cluster column name
        feature_columns: Feature columns
    
    Returns:
        dict: Recommendations per segment
    """
    print("\n" + "="*60)
    print("Marketing Recommendations by Segment")
    print("="*60)
    
    recommendations = {}
    overall_means = {col: df[col].mean() for col in feature_columns if col in df.columns}
    
    segment_names = generate_segment_names(df, cluster_column, feature_columns)
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        segment_name = segment_names[cluster_id]
        
        recs = {
            'segment_name': segment_name,
            'size': len(cluster_data),
            'percentage': len(cluster_data) / len(df) * 100,
            'recommendations': []
        }
        
        # Credit Limit based recommendations
        if 'Avg_Credit_Limit' in cluster_data.columns:
            if cluster_data['Avg_Credit_Limit'].mean() > overall_means['Avg_Credit_Limit'] * 1.3:
                recs['recommendations'].append({
                    'type': 'Product',
                    'recommendation': 'Premium Credit Card Upgrade',
                    'rationale': 'High credit limit customers - offer premium cards with rewards and benefits'
                })
            elif cluster_data['Avg_Credit_Limit'].mean() < overall_means['Avg_Credit_Limit'] * 0.7:
                recs['recommendations'].append({
                    'type': 'Product',
                    'recommendation': 'Credit Limit Increase Campaign',
                    'rationale': 'Lower credit limit - opportunity to increase limit and spending'
                })
        
        # Credit Card count recommendations
        if 'Total_Credit_Cards' in cluster_data.columns:
            if cluster_data['Total_Credit_Cards'].mean() < overall_means['Total_Credit_Cards'] * 0.8:
                recs['recommendations'].append({
                    'type': 'Strategy',
                    'recommendation': 'Additional Card Cross-Sell',
                    'rationale': 'Single or few cards - offer specialized cards (travel, cashback, etc.)'
                })
            elif cluster_data['Total_Credit_Cards'].mean() > overall_means['Total_Credit_Cards'] * 1.2:
                recs['recommendations'].append({
                    'type': 'Strategy',
                    'recommendation': 'Card Consolidation Program',
                    'rationale': 'Multiple cards - offer consolidation with better benefits'
                })
        
        # Channel preference recommendations
        if 'Total_visits_online' in cluster_data.columns and 'Total_visits_bank' in cluster_data.columns:
            online_ratio = cluster_data['Total_visits_online'].mean() / (cluster_data['Total_visits_bank'].mean() + 1)
            if online_ratio > 3:
                recs['recommendations'].append({
                    'type': 'Channel',
                    'recommendation': 'Digital-First Marketing',
                    'rationale': 'High online engagement - target via email, app push notifications, social media'
                })
            elif cluster_data['Total_visits_bank'].mean() > cluster_data['Total_visits_online'].mean() * 2:
                recs['recommendations'].append({
                    'type': 'Channel',
                    'recommendation': 'Branch-Based Campaigns',
                    'rationale': 'Branch-loyal customers - in-branch promotions and relationship manager outreach'
                })
        
        # Service interaction recommendations
        if 'Total_calls_made' in cluster_data.columns:
            if cluster_data['Total_calls_made'].mean() > overall_means['Total_calls_made'] * 1.5:
                recs['recommendations'].append({
                    'type': 'Service',
                    'recommendation': 'Proactive Service & Support',
                    'rationale': 'High call volume - assign dedicated support, proactive outreach to reduce issues'
                })
            elif cluster_data['Total_calls_made'].mean() < overall_means['Total_calls_made'] * 0.5:
                recs['recommendations'].append({
                    'type': 'Service',
                    'recommendation': 'Self-Service Optimization',
                    'rationale': 'Low call volume - promote self-service tools, reduce support costs'
                })
        
        recommendations[cluster_id] = recs
        
        print(f"\n{segment_name} (Cluster {cluster_id}):")
        print(f"  Size: {recs['size']:,} customers ({recs['percentage']:.1f}%)")
        print(f"  Recommendations:")
        for rec in recs['recommendations']:
            print(f"    - [{rec['type']}] {rec['recommendation']}")
            print(f"      Reason: {rec['rationale']}")
    
    return recommendations


def calculate_segment_value(df, cluster_column):
    """
    Calculate business value of each segment.
    
    Args:
        df: DataFrame with clusters
        cluster_column: Cluster column name
    
    Returns:
        DataFrame: Segment value analysis
    """
    print("\n" + "="*60)
    print("Segment Value Analysis")
    print("="*60)
    
    value_analysis = []
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_data = df[df[cluster_column] == cluster_id]
        
        analysis = {
            'cluster': cluster_id,
            'size': len(cluster_data),
            'estimated_value': 0
        }
        
        # Estimate value based on credit card features
        if 'Avg_Credit_Limit' in cluster_data.columns:
            analysis['total_credit_limit'] = cluster_data['Avg_Credit_Limit'].sum()
            analysis['avg_credit_limit'] = cluster_data['Avg_Credit_Limit'].mean()
            # Higher credit limit = higher potential spending = more revenue
            analysis['estimated_value'] = cluster_data['Avg_Credit_Limit'].mean() * 0.15  # Assume 15% utilization
        
        if 'Total_Credit_Cards' in cluster_data.columns:
            analysis['avg_cards'] = cluster_data['Total_Credit_Cards'].mean()
            # More cards = more fees and transaction revenue
            analysis['estimated_value'] = analysis.get('estimated_value', 0) + cluster_data['Total_Credit_Cards'].mean() * 50
        
        # Channel engagement value (lower service cost for digital)
        if 'Total_visits_online' in cluster_data.columns and 'Total_visits_bank' in cluster_data.columns:
            online_ratio = cluster_data['Total_visits_online'].mean() / (cluster_data['Total_visits_bank'].mean() + 1)
            # Digital customers have lower service costs
            if online_ratio > 2:
                analysis['service_cost_savings'] = len(cluster_data) * 20  # $20 per customer saved
            else:
                analysis['service_cost_savings'] = 0
        
        # Service interaction cost (high calls = high cost)
        if 'Total_calls_made' in cluster_data.columns:
            analysis['avg_calls'] = cluster_data['Total_calls_made'].mean()
            # High call volume increases service costs
            analysis['service_cost'] = cluster_data['Total_calls_made'].mean() * 5  # $5 per call
            analysis['estimated_value'] = analysis.get('estimated_value', 0) - analysis['service_cost']
        
        value_analysis.append(analysis)
        
        print(f"\nCluster {cluster_id}:")
        print(f"  Size: {analysis['size']:,} customers")
        if 'avg_income' in analysis:
            print(f"  Avg Income: ${analysis['avg_income']:,.0f}")
        if 'avg_balance' in analysis:
            print(f"  Avg Balance: ${analysis['avg_balance']:,.0f}")
        print(f"  Estimated Value: ${analysis['estimated_value']:,.0f}")
    
    return pd.DataFrame(value_analysis)


def main():
    """Main business insights pipeline"""
    print("="*60)
    print("Customer Segmentation - Business Insights")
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
    
    if 'kmeans_cluster' in df.columns:
        # Generate recommendations
        recommendations = generate_marketing_recommendations(df, 'kmeans_cluster', feature_columns)
        
        # Save recommendations
        os.makedirs(RESULTS_DIR, exist_ok=True)
        # Convert keys to strings and convert numpy types for JSON
        def convert_to_json_serializable(obj):
            if isinstance(obj, dict):
                return {str(k): convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            else:
                return obj
        
        recommendations_serializable = convert_to_json_serializable(recommendations)
        recs_path = os.path.join(RESULTS_DIR, "marketing_recommendations.json")
        with open(recs_path, 'w') as f:
            json.dump(recommendations_serializable, f, indent=2)
        print(f"\n[OK] Saved recommendations to {recs_path}")
        
        # Calculate segment value
        value_analysis = calculate_segment_value(df, 'kmeans_cluster')
        
        # Save value analysis
        value_path = os.path.join(RESULTS_DIR, "segment_value_analysis.csv")
        value_analysis.to_csv(value_path, index=False)
        print(f"[OK] Saved value analysis to {value_path}")
        
        # Generate segment names
        segment_names = generate_segment_names(df, 'kmeans_cluster', feature_columns)
        # Convert keys to strings for JSON
        segment_names_str = {str(k): v for k, v in segment_names.items()}
        names_path = os.path.join(RESULTS_DIR, "segment_names.json")
        with open(names_path, 'w') as f:
            json.dump(segment_names_str, f, indent=2)
        print(f"[OK] Saved segment names to {names_path}")
    
    print("\n" + "="*60)
    print("[OK] Business insights generation complete!")
    print("="*60)


if __name__ == "__main__":
    main()

