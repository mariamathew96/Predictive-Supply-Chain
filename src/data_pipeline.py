import os
import pandas as pd
import numpy as np

RAW_DATA_DIR = os.path.join("data", "raw")
PROCESSED_DATA_DIR = os.path.join("data", "processed")

def load_data():
    """Loads raw datasets from the data/raw directory."""
    files_needed = {
        'orders': 'olist_orders_dataset.csv',
        'items': 'olist_order_items_dataset.csv',
        'products': 'olist_products_dataset.csv',
        'customers': 'olist_customers_dataset.csv',
        'sellers': 'olist_sellers_dataset.csv'
    }
    
    data = {}
    for key, filename in files_needed.items():
        filepath = os.path.join(RAW_DATA_DIR, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing required dataset: {filepath}. Please download from Kaggle and place it in the raw data folder.")
        print(f"Loading {filename}...")
        data[key] = pd.read_csv(filepath)
    
    return data

def merge_data(data):
    """Merges the relational datasets into a single dataframe."""
    print("Merging datasets...")
    # Merge items with orders
    df = pd.merge(data['orders'], data['items'], on='order_id', how='inner')
    
    # Merge with products
    df = pd.merge(df, data['products'], on='product_id', how='left')
    
    # Merge with customers
    df = pd.merge(df, data['customers'], on='customer_id', how='left')
    
    # Merge with sellers
    df = pd.merge(df, data['sellers'], on='seller_id', how='left')
    
    return df

def clean_and_engineer_features(df):
    """Cleans data and engineers features for the Predictive Logistics model."""
    print("Cleaning data and engineering features...")
    
    # 1. Convert timestamps
    time_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
        'shipping_limit_date'
    ]
    
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    # Filter out canceled/unavailable orders, keep only delivered ones for training
    df = df[df['order_status'] == 'delivered'].copy()
    
    # Drop rows where critical timestamps are missing
    df.dropna(subset=['order_purchase_timestamp', 'order_estimated_delivery_date', 'order_delivered_customer_date'], inplace=True)
    
    # 2. Engineer Target Variable: is_late
    # 1 if delivered after estimated date, else 0
    df['is_late'] = (df['order_delivered_customer_date'] > df['order_estimated_delivery_date']).astype(int)
    
    # 3. Engineer Features (Using ONLY data available at checkout)
    # Temporal Features
    df['purchase_hour'] = df['order_purchase_timestamp'].dt.hour
    df['purchase_day_of_week'] = df['order_purchase_timestamp'].dt.dayofweek
    df['purchase_month'] = df['order_purchase_timestamp'].dt.month
    
    # Estimated duration (days)
    df['estimated_delivery_days'] = (df['order_estimated_delivery_date'] - df['order_purchase_timestamp']).dt.total_seconds() / (24 * 3600)
    
    # Geospatial Corridors
    df['is_interstate'] = (df['customer_state'] != df['seller_state']).astype(int)
    
    # Product characteristics
    # Impute missing product dimensions with median
    for col in ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']:
        df[col] = df[col].fillna(df[col].median())
        
    df['product_volume_cm3'] = df['product_length_cm'] * df['product_height_cm'] * df['product_width_cm']
    
    # 4. Select final features for modeling
    # We only keep features that would be known at the moment the customer clicks "checkout".
    features_to_keep = [
        'order_id', # Keep for tracking
        'price',
        'freight_value',
        'purchase_hour',
        'purchase_day_of_week',
        'purchase_month',
        'estimated_delivery_days',
        'is_interstate',
        'customer_state',
        'seller_state',
        'product_weight_g',
        'product_volume_cm3',
        'product_category_name',
        'is_late' # Target
    ]
    
    final_df = df[features_to_keep].copy()
    
    # Impute categorical missing values
    final_df['product_category_name'] = final_df['product_category_name'].fillna('unknown')
    
    # Drop any remaining rows with NaNs in features
    final_df.dropna(inplace=True)
    
    return final_df

def run_pipeline():
    try:
        data = load_data()
        merged_df = merge_data(data)
        final_df = clean_and_engineer_features(merged_df)
        
        output_path = os.path.join(PROCESSED_DATA_DIR, 'model_data.csv')
        print(f"Saving processed data to {output_path}...")
        final_df.to_csv(output_path, index=False)
        print("Data pipeline completed successfully!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure the Kaggle dataset is downloaded to the data/raw/ directory.")

if __name__ == "__main__":
    run_pipeline()
