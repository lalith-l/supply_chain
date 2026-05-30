#!/bin/bash
set -e

echo "Starting Supply Chain Demand Forecasting Pipeline..."

# Ensure we're in the right directory
cd "$(dirname "$0")"

# Activate virtual environment
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
else
    echo "Error: Virtual environment 'venv' not found. Please create it and install requirements."
    exit 1
fi

echo "--- 1/5: Processing Raw Data ---"
python -m src.data.make_dataset

echo "--- 2/5: Feature Engineering ---"
python -m src.features.build_features

echo "--- 3/5: Training Models ---"
python -m src.models.train_xgb
python -m src.models.train_lgbm

echo "--- 4/5: Precomputing SHAP Explainability ---"
python -m src.models.explain

echo "--- 5/5: Starting Streamlit Dashboard ---"
streamlit run app/dashboard.py
