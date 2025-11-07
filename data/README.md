# Credit Card Customer Data

## Dataset Information

This project uses the **Credit Card Customer Data** from AllLife Bank case study.

### Dataset Details

- **File Name**: `Credit Card Customer Data.xlsx`
- **Number of Records**: 655 customers
- **Number of Features**: 7 columns

### Columns Description

1. **Sl_No** - Customer Serial Number (ID column, exclude from clustering)
2. **Customer Key** - Customer identification (ID column, exclude from clustering)
3. **Avg_Credit_Limit** - Average credit limit (currency not specified, assume USD)
4. **Total_Credit_Cards** - Total number of credit cards owned by customer
5. **Total_visits_bank** - Total number of bank visits
6. **Total_visits_online** - Total number of online visits
7. **Total_calls_made** - Total number of calls made to customer service

### Features Used for Clustering

The following features are used for customer segmentation:
- `Avg_Credit_Limit`
- `Total_Credit_Cards`
- `Total_visits_bank`
- `Total_visits_online`
- `Total_calls_made`

### Data Characteristics

- **No Missing Values**: All 655 records are complete
- **All Numeric**: All columns are of int64 data type
- **Ready for Clustering**: Data is clean and requires minimal preprocessing

## How to Use

1. Place the `Credit Card Customer Data.xlsx` file in this directory (`data/`)
2. The data loader will automatically detect and load the Excel file
3. If Excel file is not found, the system will fall back to CSV format

## Data Preprocessing

The system automatically:
- Loads Excel or CSV files
- Excludes ID columns (Sl_No, Customer Key)
- Handles outliers using IQR method
- Scales features using StandardScaler
- Prepares data for clustering algorithms

## Business Context

**Problem Statement**: AllLife Bank wants to focus on its credit card customer base. The Marketing team proposes personalized campaigns, and the Operations team wants to upgrade service delivery.

**Objective**: Identify different segments in the existing customer base based on:
- Spending patterns (credit limit, number of cards)
- Past interactions (bank visits, online visits, calls made)

This segmentation will enable:
- Personalized marketing campaigns
- Targeted product offers
- Improved customer service delivery
- Better resource allocation
