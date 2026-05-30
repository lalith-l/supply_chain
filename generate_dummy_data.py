import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_dummy_data(raw_dir='data/raw', num_days=100, num_items=100, store_id='CA_1'):
    os.makedirs(raw_dir, exist_ok=True)
    
    print("Generating dummy sales_train_evaluation.csv...")
    # Generate sales data
    item_ids = [f'HOBBIES_1_{str(i).zfill(3)}' for i in range(1, num_items + 1)]
    dept_id = 'HOBBIES_1'
    cat_id = 'HOBBIES'
    state_id = 'CA'
    
    sales_data = []
    for item in item_ids:
        row = {
            'id': f'{item}_{store_id}_evaluation',
            'item_id': item,
            'dept_id': dept_id,
            'cat_id': cat_id,
            'store_id': store_id,
            'state_id': state_id
        }
        for d in range(1, num_days + 1):
            row[f'd_{d}'] = np.random.poisson(lam=2.0)
        sales_data.append(row)
        
    sales_df = pd.DataFrame(sales_data)
    sales_df.to_csv(os.path.join(raw_dir, 'sales_train_evaluation.csv'), index=False)
    
    print("Generating dummy calendar.csv...")
    # Generate calendar
    start_date = datetime(2011, 1, 29)
    calendar_data = []
    current_yr_wk = 11101
    
    for d in range(1, num_days + 1):
        current_date = start_date + timedelta(days=d-1)
        # simplistic wm_yr_wk increment every 7 days
        if d > 1 and (d - 1) % 7 == 0:
            current_yr_wk += 1
            
        calendar_data.append({
            'd': f'd_{d}',
            'date': current_date.strftime('%Y-%m-%d'),
            'wm_yr_wk': current_yr_wk,
            'weekday': current_date.strftime('%A'),
            'wday': current_date.weekday() + 1,
            'month': current_date.month,
            'year': current_date.year,
            'event_name_1': np.nan,
            'event_type_1': np.nan,
            'event_name_2': np.nan,
            'event_type_2': np.nan,
            'snap_CA': np.random.choice([0, 1]),
            'snap_TX': np.random.choice([0, 1]),
            'snap_WI': np.random.choice([0, 1])
        })
        
    calendar_df = pd.DataFrame(calendar_data)
    calendar_df.to_csv(os.path.join(raw_dir, 'calendar.csv'), index=False)
    
    print("Generating dummy sell_prices.csv...")
    # Generate sell prices
    prices_data = []
    unique_weeks = calendar_df['wm_yr_wk'].unique()
    
    for item in item_ids:
        # Base price per item
        base_price = round(np.random.uniform(1.0, 10.0), 2)
        for wk in unique_weeks:
            # Slight price variation
            price = round(base_price + np.random.normal(0, 0.1), 2)
            prices_data.append({
                'store_id': store_id,
                'item_id': item,
                'wm_yr_wk': wk,
                'sell_price': price
            })
            
    prices_df = pd.DataFrame(prices_data)
    prices_df.to_csv(os.path.join(raw_dir, 'sell_prices.csv'), index=False)
    print("Done generating dummy data!")

if __name__ == '__main__':
    generate_dummy_data()
