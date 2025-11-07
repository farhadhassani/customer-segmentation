"""
MCC-Based Personas: Turn raw transactions into spend themes
- Aggregate by Merchant Category Codes (MCC)
- Apply NMF to extract spend themes
- Cluster on themes + intensity
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize
import warnings
warnings.filterwarnings('ignore')


def create_mcc_features(transactions_df, customer_col='customer_id', 
                       mcc_col='mcc', amount_col='amount'):
    """
    Aggregate transactions by MCC and normalize to proportions.
    
    Args:
        transactions_df: DataFrame with transaction data
        customer_col: Customer identifier column
        mcc_col: Merchant Category Code column
        amount_col: Transaction amount column
    
    Returns:
        DataFrame: customers × MCC spend proportions
    """
    print("="*70)
    print("MCC-BASED PERSONA FEATURE ENGINEERING")
    print("="*70)
    
    # Aggregate spend by customer and MCC
    mcc_spend = transactions_df.groupby([customer_col, mcc_col])[amount_col].sum().reset_index()
    mcc_pivot = mcc_spend.pivot(index=customer_col, columns=mcc_col, values=amount_col)
    mcc_pivot = mcc_pivot.fillna(0)
    
    print(f"\n[OK] Aggregated {len(transactions_df):,} transactions")
    print(f"     Customers: {len(mcc_pivot):,}")
    print(f"     MCC categories: {mcc_pivot.shape[1]}")
    
    # Normalize to proportions (row-wise)
    mcc_proportions = pd.DataFrame(
        normalize(mcc_pivot.values, norm='l1', axis=1),
        index=mcc_pivot.index,
        columns=mcc_pivot.columns
    )
    
    print(f"[OK] Normalized to proportions (sum to 1.0 per customer)")
    
    return mcc_proportions


def extract_spend_themes(mcc_proportions, n_components=10, random_state=42):
    """
    Extract spend themes using Non-negative Matrix Factorization (NMF).
    
    Args:
        mcc_proportions: DataFrame of customers × MCC proportions
        n_components: Number of themes to extract
        random_state: Random seed
    
    Returns:
        tuple: (theme_scores, theme_loadings, theme_names)
            - theme_scores: customers × themes (how much each customer exhibits each theme)
            - theme_loadings: themes × MCCs (what each theme represents)
            - theme_names: Interpretable theme names
    """
    print(f"\nExtracting {n_components} spend themes using NMF...")
    
    # Fit NMF
    nmf = NMF(n_components=n_components, random_state=random_state, max_iter=500)
    theme_scores = nmf.fit_transform(mcc_proportions.values)
    
    # Theme loadings (what MCCs define each theme)
    theme_loadings = nmf.components_
    
    # Create DataFrame
    theme_scores_df = pd.DataFrame(
        theme_scores,
        index=mcc_proportions.index,
        columns=[f'Theme_{i+1}' for i in range(n_components)]
    )
    
    # Interpret themes (top MCCs per theme)
    theme_loadings_df = pd.DataFrame(
        theme_loadings,
        columns=mcc_proportions.columns,
        index=[f'Theme_{i+1}' for i in range(n_components)]
    )
    
    # Generate interpretable theme names
    theme_names = []
    mcc_descriptions = {
        # Common MCC categories (simplified)
        '5411': 'Groceries', '5812': 'Restaurants', '5814': 'Fast Food',
        '7011': 'Hotels', '4511': 'Airlines', '5970': 'Arts & Crafts',
        '5942': 'Books', '5999': 'Misc Retail', '5542': 'Gas Stations',
        '5912': 'Pharmacies', '5311': 'Department Stores'
    }
    
    for i, theme in enumerate(theme_loadings_df.index):
        top_mccs = theme_loadings_df.loc[theme].nlargest(3).index.tolist()
        top_descriptions = [mcc_descriptions.get(mcc, mcc) for mcc in top_mccs]
        theme_name = f"{theme} ({', '.join(top_descriptions[:2])})"
        theme_names.append(theme_name)
    
    print(f"[OK] Extracted {n_components} spend themes")
    print("\nTop themes per customer (sample):")
    print(theme_scores_df.head())
    
    return theme_scores_df, theme_loadings_df, theme_names


def create_mcc_persona_features(transactions_df, customer_col='customer_id',
                               mcc_col='mcc', amount_col='amount',
                               n_themes=10, random_state=42):
    """
    Complete pipeline: MCC → proportions → themes → features.
    
    Args:
        transactions_df: Transaction DataFrame
        customer_col: Customer identifier
        mcc_col: MCC column
        amount_col: Amount column
        n_themes: Number of themes to extract
        random_state: Random seed
    
    Returns:
        DataFrame: Customer features including theme scores and intensity
    """
    # Step 1: Create MCC proportions
    mcc_proportions = create_mcc_features(
        transactions_df, customer_col, mcc_col, amount_col
    )
    
    # Step 2: Extract themes
    theme_scores, theme_loadings, theme_names = extract_spend_themes(
        mcc_proportions, n_components=n_themes, random_state=random_state
    )
    
    # Step 3: Add intensity features
    intensity_features = pd.DataFrame(index=mcc_proportions.index)
    intensity_features['total_spend'] = transactions_df.groupby(customer_col)[amount_col].sum()
    intensity_features['transaction_count'] = transactions_df.groupby(customer_col).size()
    intensity_features['avg_transaction'] = intensity_features['total_spend'] / intensity_features['transaction_count']
    intensity_features['mcc_diversity'] = (mcc_proportions > 0).sum(axis=1)  # Number of unique MCCs
    
    # Combine theme scores and intensity
    persona_features = pd.concat([theme_scores, intensity_features], axis=1)
    
    print(f"\n[OK] Created persona features: {persona_features.shape[1]} features")
    print(f"     - {n_themes} theme scores")
    print(f"     - {len(intensity_features.columns)} intensity features")
    
    return persona_features, theme_names


if __name__ == "__main__":
    # Example usage
    n_customers = 1000
    n_transactions = 10000
    
    sample_transactions = pd.DataFrame({
        'customer_id': np.random.randint(1, n_customers + 1, n_transactions),
        'mcc': np.random.choice(['5411', '5812', '7011', '4511', '5542'], n_transactions),
        'amount': np.random.exponential(50, n_transactions)
    })
    
    features, themes = create_mcc_persona_features(sample_transactions)
    print(f"\nSample features:\n{features.head()}")

