import pandas as pd
import numpy as np
import os
import argparse

def reduce_mem_usage(df, verbose=True):
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024**2    
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)    
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose: print('Mem. usage decreased to {:5.2f} Mb ({:.1f}% reduction)'.format(end_mem, 100 * (start_mem - end_mem) / start_mem))
    return df

def main(raw_dir='data/raw', processed_dir='data/processed', subset=True):
    print("Loading raw data...")
    try:
        sales = pd.read_csv(os.path.join(raw_dir, 'sales_train_evaluation.csv'))
        calendar = pd.read_csv(os.path.join(raw_dir, 'calendar.csv'))
        prices = pd.read_csv(os.path.join(raw_dir, 'sell_prices.csv'))
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure you have placed 'sales_train_evaluation.csv', 'calendar.csv', and 'sell_prices.csv' into the 'data/raw/' directory.")
        import sys
        sys.exit(1)

    if subset:
        print("Subsetting to 1 store and 100 items for faster iteration...")
        # Take store CA_1 and first 100 unique items
        sales = sales[sales['store_id'] == 'CA_1'].copy()
        top_items = sales['item_id'].unique()[:100]
        sales = sales[sales['item_id'].isin(top_items)].copy()

    print(f"Sales shape after subsetting: {sales.shape}")
    
    # Melt the sales data
    print("Melting sales data...")
    id_vars = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    sales_melt = pd.melt(sales, id_vars=id_vars, var_name='d', value_name='units_sold')
    
    # Optimize memory before merges
    sales_melt = reduce_mem_usage(sales_melt)
    calendar = reduce_mem_usage(calendar)
    prices = reduce_mem_usage(prices)

    # Merge calendar
    print("Merging calendar...")
    # calendar has 'd' column like 'd_1', 'd_2', ..., 'd_1969'
    df = pd.merge(sales_melt, calendar, on='d', how='left')
    
    # Merge prices
    print("Merging prices...")
    df = pd.merge(df, prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')

    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Save processed data
    output_path = os.path.join(processed_dir, 'merged_data.parquet')
    print(f"Saving merged data to {output_path}...")
    df.to_parquet(output_path, index=False)
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process raw M5 data")
    parser.add_argument('--full', action='store_true', help='Use the full dataset instead of a subset')
    args = parser.parse_args()
    
    main(subset=not args.full)
