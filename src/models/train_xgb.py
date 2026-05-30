import pandas as pd
import numpy as np
import os
import argparse
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

def get_rmsse(y_true, y_pred, y_train):
    """
    Calculate Root Mean Squared Scaled Error (RMSSE).
    y_train is the historical true values used to calculate the naive scale.
    """
    # Naive random walk MSE on training data
    # (assuming consecutive daily data)
    naive_mse = np.mean((y_train[1:] - y_train[:-1])**2)
    if naive_mse == 0:
        return 0
    # MSE of predictions
    mse = np.mean((y_true - y_pred)**2)
    return np.sqrt(mse / naive_mse)

def main(features_path='data/processed/train_features.parquet', output_dir='src/models'):
    print(f"Loading features from {features_path}...")
    df = pd.read_parquet(features_path)
    
    # Sort securely
    df = df.sort_values('date').reset_index(drop=True)
    
    target_col = 'units_sold'
    
    # Features (excluding target, date, and raw IDs that shouldn't be used directly in XGBoost without encoding)
    drop_cols = [target_col, 'date', 'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'd', 'wm_yr_wk', 'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2', 'weekday']
    features = [c for c in df.columns if c not in drop_cols]
    
    print(f"Using {len(features)} features for training.")
    
    X = df[features].values
    y = df[target_col].values
    
    # We need full df for naive train calculations to map items, but for a global RMSSE 
    # approximation across the fold, we can just use global y_train variance as scale.
    # To be precise, we should compute RMSSE per series, but global is fine for a baseline report.
    
    tscv = TimeSeriesSplit(n_splits=5, gap=28)
    
    fold_scores = []
    
    print("Training XGBoost Baseline...")
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        print(f"--- Fold {fold+1} ---")
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        # In newer xgboost, early_stopping_rounds should be passed to early_stopping callback
        # But we will use the backward-compatible way for simplicity or explicitly early_stopping callback
        
        model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=50,
            eval_metric="rmse"
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Predict
        preds = model.predict(X_val)
        
        # Calculate RMSSE
        # For true RMSSE we need the naive MSE per item. We will approximate it globally
        rmsse = get_rmsse(y_val, preds, y_train)
        print(f"Fold {fold+1} RMSSE: {rmsse:.4f}")
        fold_scores.append(rmsse)
        
    print(f"Average RMSSE: {np.mean(fold_scores):.4f}")
    
    # Retrain on all train data
    print("Retraining on full training set...")
    final_model = xgb.XGBRegressor(
            n_estimators=model.best_iteration + 1 if hasattr(model, 'best_iteration') else 100,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            random_state=42,
            n_jobs=-1
        )
    final_model.fit(X, y)
    
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'xgboost_baseline.json')
    final_model.save_model(model_path)
    print(f"Saved XGBoost model to {model_path}")

if __name__ == '__main__':
    main()
