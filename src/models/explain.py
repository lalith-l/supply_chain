import pandas as pd
import numpy as np
import os
import shap
import lightgbm as lgb
import pickle

def main(features_path='data/processed/test_features.parquet', 
         model_path='src/models/lgbm_champion.txt',
         output_dir='data/processed'):
    print(f"Loading test features from {features_path}...")
    df = pd.read_parquet(features_path)
    
    print(f"Loading LightGBM model from {model_path}...")
    booster = lgb.Booster(model_file=model_path)
    
    target_col = 'units_sold'
    
    # We must apply the same transformations as training
    df['item_id'] = df['item_id'].astype('category')
    df['store_id'] = df['store_id'].astype('category')
    
    drop_cols = [target_col, 'date', 'id', 'dept_id', 'cat_id', 'state_id', 'd', 'wm_yr_wk', 'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2', 'weekday']
    features = [c for c in df.columns if c not in drop_cols]
    
    X = df[features]
    
    print("Generating predictions...")
    preds = booster.predict(X)
    df['forecast'] = preds
    
    # We will pick a subset of 20 items to cache SHAP values for the dashboard to keep it fast
    top_items = df['item_id'].value_counts().index[:20]
    sample_df = df[df['item_id'].isin(top_items)].copy()
    X_sample = sample_df[features]
    
    print("Initializing SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(booster)
    
    print("Computing SHAP values for sample...")
    # Compute shap values
    shap_values = explainer(X_sample)
    
    # Save the sample dataset with forecasts and the SHAP values
    out_sample_path = os.path.join(output_dir, 'dashboard_sample.parquet')
    sample_df.to_parquet(out_sample_path, index=False)
    
    out_shap_path = os.path.join(output_dir, 'dashboard_shap_values.pkl')
    with open(out_shap_path, 'wb') as f:
        # We save the explainer expected_value and the shap values array
        pickle.dump({
            'expected_value': explainer.expected_value,
            'shap_values': shap_values.values,
            'features': features,
            'data': X_sample.values
        }, f)
        
    print(f"Saved dashboard cache to {output_dir}")

if __name__ == '__main__':
    main()
