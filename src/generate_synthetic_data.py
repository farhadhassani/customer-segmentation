"""
Generate synthetic customer data for testing
"""

import pandas as pd
import numpy as np
from src.config import *


def generate_credit_card_customer_data(n_samples=655, random_state=42):
    """
    Generate synthetic Credit Card Customer Data matching the real dataset structure.
    
    Args:
        n_samples: Number of customers to generate (default 655 to match real data)
        random_state: Random seed
    
    Returns:
        DataFrame: Synthetic credit card customer data
    """
    np.random.seed(random_state)
    
    print(f"Generating synthetic Credit Card Customer Data with {n_samples:,} samples...")
    
    # Generate data matching the real dataset characteristics
    # Based on real data: Avg_Credit_Limit ~34.5K (std 37.4K), range 3K-200K
    avg_credit_limit = np.random.lognormal(10.0, 0.9, n_samples)
    avg_credit_limit = np.clip(avg_credit_limit, 3000, 200000)
    
    # Total_Credit_Cards: mean ~4.7, range 1-10
    total_credit_cards = np.random.poisson(4.7, n_samples)
    total_credit_cards = np.clip(total_credit_cards, 1, 10)
    
    # Total_visits_bank: mean ~2.4, range 0-5
    total_visits_bank = np.random.poisson(2.4, n_samples)
    total_visits_bank = np.clip(total_visits_bank, 0, 5)
    
    # Total_visits_online: mean ~2.6, range 0-15 (right-skewed)
    total_visits_online = np.random.exponential(2.6, n_samples)
    total_visits_online = np.clip(total_visits_online, 0, 15).astype(int)
    
    # Total_calls_made: mean ~3.6, range 0-10
    total_calls_made = np.random.poisson(3.6, n_samples)
    total_calls_made = np.clip(total_calls_made, 0, 10)
    
    # Create correlations (as observed in real data)
    # High credit limit -> more cards, more online visits
    high_limit_mask = avg_credit_limit > np.percentile(avg_credit_limit, 70)
    total_credit_cards[high_limit_mask] = np.clip(
        total_credit_cards[high_limit_mask] + np.random.randint(1, 3, high_limit_mask.sum()),
        1, 10
    )
    total_visits_online[high_limit_mask] = np.clip(
        total_visits_online[high_limit_mask] + np.random.randint(2, 5, high_limit_mask.sum()),
        0, 15
    )
    
    # Low credit limit -> more calls, fewer bank visits
    low_limit_mask = avg_credit_limit < np.percentile(avg_credit_limit, 30)
    total_calls_made[low_limit_mask] = np.clip(
        total_calls_made[low_limit_mask] + np.random.randint(2, 4, low_limit_mask.sum()),
        0, 10
    )
    
    data = {
        'Sl_No': range(1, n_samples + 1),
        'Customer Key': np.random.randint(10000, 99999, n_samples),
        'Avg_Credit_Limit': avg_credit_limit.astype(int),
        'Total_Credit_Cards': total_credit_cards.astype(int),
        'Total_visits_bank': total_visits_bank.astype(int),
        'Total_visits_online': total_visits_online.astype(int),
        'Total_calls_made': total_calls_made.astype(int)
    }
    
    df = pd.DataFrame(data)
    
    # Remove duplicates to match real data preprocessing
    df = df[~df.duplicated()].reset_index(drop=True)
    
    print(f"[OK] Generated {len(df):,} unique customers")
    return df


def generate_synthetic_customers(n_samples=1000, random_state=42):
    """
    Generate synthetic bank customer data (legacy function for backward compatibility).
    
    Args:
        n_samples: Number of customers to generate
        random_state: Random seed
    
    Returns:
        DataFrame: Synthetic customer data
    """
    return generate_credit_card_customer_data(n_samples, random_state)
    
    # Create some correlations for realistic segments
    # High-value customers: high income, high balance, many products
    high_value_mask = np.random.choice(n_samples, size=int(n_samples * 0.2), replace=False)
    data['income'] = np.array(data['income'])
    data['account_balance'] = np.array(data['account_balance'])
    data['number_of_products'] = np.array(data['number_of_products'])
    
    data['income'][high_value_mask] = np.random.lognormal(11.0, 0.6, len(high_value_mask))
    data['account_balance'][high_value_mask] = np.random.lognormal(9.5, 0.8, len(high_value_mask))
    data['number_of_products'][high_value_mask] = np.random.poisson(4.5, len(high_value_mask))
    
    # Young mobile users: high online logins, low ATM visits
    young_mobile_mask = np.random.choice(n_samples, size=int(n_samples * 0.25), replace=False)
    data['age'] = np.array(data['age'])
    data['online_logins'] = np.array(data['online_logins'])
    data['atm_visits'] = np.array(data['atm_visits'])
    
    data['age'][young_mobile_mask] = np.random.randint(18, 35, len(young_mobile_mask))
    data['online_logins'][young_mobile_mask] = np.random.poisson(30, len(young_mobile_mask))
    data['atm_visits'][young_mobile_mask] = np.random.poisson(2, len(young_mobile_mask))
    
    # Cap values
    data['age'] = np.clip(data['age'], 18, 80)
    data['number_of_products'] = np.clip(data['number_of_products'], 0, 10)
    data['online_logins'] = np.clip(data['online_logins'], 0, 100)
    data['atm_visits'] = np.clip(data['atm_visits'], 0, 50)
    
    df = pd.DataFrame(data)
    
    print(f"[OK] Generated {len(df):,} customer records")
    print(f"  - Age range: {df['age'].min()}-{df['age'].max()}")
    print(f"  - Income range: ${df['income'].min():.0f}-${df['income'].max():.0f}")
    print(f"  - Products per customer: {df['number_of_products'].mean():.1f}")
    
    return df


if __name__ == "__main__":
    # Generate and save synthetic data
    df = generate_synthetic_customers(n_samples=1000)
    
    # Save to data directory
    import os
    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, "customer_data.csv")
    df.to_csv(output_path, index=False)
    print(f"\n[OK] Saved synthetic dataset to {output_path}")
    
    print("\nFirst few rows:")
    print(df.head())

