import pandas as pd
import numpy as np
import os
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

def get_rmsse(y_true, y_pred, y_train):
    naive_mse = np.mean((y_train[1:] - y_train[:-1])**2)
    if naive_mse == 0:
        return 0
    mse = np.mean((y_true - y_pred)**2)
    return np.sqrt(mse / naive_mse)

def main(features_path='data/processed/train_features.parquet', output_dir='src/models'):
    print(f"Loading features from {features_path}...")
    df = pd.read_parquet(features_path)
    
    # Sort securely
    df = df.sort_values('date').reset_index(drop=True)
    
    target_col = 'units_sold'
    
    # Convert item_id and store_id to category for native LightGBM handling
    df['item_id'] = df['item_id'].astype('category')
    df['store_id'] = df['store_id'].astype('category')
    
    # We will also use target encoded features, but providing the raw categorical IDs allows LGBM to build specific trees.
    categorical_features = ['item_id', 'store_id']
    
    drop_cols = [target_col, 'date', 'id', 'dept_id', 'cat_id', 'state_id', 'd', 'wm_yr_wk', 'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2', 'weekday']
    features = [c for c in df.columns if c not in drop_cols]
    
    print(f"Using {len(features)} features for training. Categorical: {categorical_features}")
    
    X = df[features]
    y = df[target_col]
    
    tscv = TimeSeriesSplit(n_splits=5, gap=28)
    
    fold_scores = []
    
    print("Training LightGBM Champion...")
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        print(f"--- Fold {fold+1} ---")
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        # We can use LGBMRegressor directly
        model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        # In newer lgbm, early_stopping should be passed as callback
        callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks
        )
        
        preds = model.predict(X_val)
        
        rmsse = get_rmsse(y_val.values, preds, y_train.values)
        print(f"Fold {fold+1} RMSSE: {rmsse:.4f}")
        fold_scores.append(rmsse)
        
    print(f"Average LightGBM RMSSE: {np.mean(fold_scores):.4f}")
    
    print("Retraining on full training set...")
    final_model = lgb.LGBMRegressor(
        n_estimators=model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ else 200,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X, y)
    
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'lgbm_champion.txt')
    final_model.booster_.save_model(model_path)
    print(f"Saved LightGBM model to {model_path}")

if __name__ == '__main__':
    main()
