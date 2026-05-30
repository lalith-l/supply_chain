# Supply Chain Demand Forecasting with Explainability

This project predicts spare parts demand across distribution centers using XGBoost and LightGBM with a robust time-series feature engineering pipeline, ensuring no data leakage. It also features a SHAP explainability layer to determine the exact drivers of any given prediction, visualized via a Streamlit dashboard.

## Prerequisites

Ensure you have placed the M5 dataset files into the `data/raw/` folder. You will need:
1. `sales_train_evaluation.csv`
2. `calendar.csv`
3. `sell_prices.csv`

*(Note: The pipeline automatically subsets the data to the first 100 items of store CA_1 for fast iteration. To use the full data, remove the subsetting logic in `src/data/make_dataset.py`)*

## Setup

A virtual environment is recommended.
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

*(On macOS with ARM, LightGBM might require `libomp`. Run `brew install libomp` prior to `pip install`)*

## Running the Pipeline

You can run the pipeline sequentially by executing the scripts in order:

### 1. Data Preparation
Merge the datasets and optimize memory usage.
```bash
source venv/bin/activate
python -m src.data.make_dataset
```

### 2. Feature Engineering
Build strictly leakage-free rolling, lag, and OOF target-encoded features.
```bash
python -m src.features.build_features
```

### 3. Model Training
Train the XGBoost Baseline and LightGBM Champion models (evaluates over a 5-fold TimeSeries CV).
```bash
python -m src.models.train_xgb
python -m src.models.train_lgbm
```

### 4. Explainability (SHAP)
Precompute the SHAP values on a subset to ensure the Streamlit dashboard loads instantly.
```bash
python -m src.models.explain
```

### 5. Launch the Dashboard
Start the Streamlit web application.
```bash
streamlit run app/dashboard.py
```
This will open your browser automatically.
