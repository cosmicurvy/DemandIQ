```text
Raw CSVs (train, test, stores, oil, holidays, transactions)
        │
        ▼
[1. Data Ingestion]        src/ingestion.py   ──► Cleans oil prices, holiday transfers, earthquake flags
        │
        ▼
[2. Feature Engineering]   src/features.py    ──► Leakage-free lags (≥16d), rolling stats, promos, paydays
        │
        ▼
[3. Model Training]        src/train.py       ──► Global LightGBM (Point + P90 Quantile) + MLflow Tracking
        │
        ├──► [Backtest]    val_predictions.parquet (2017-08-01 to 2017-08-15)
        └──► [Inference]   src/predict.py ──► future_forecasts.parquet (test.csv)
        │
        ▼
[4. Inventory Engine]      src/inventory.py   ──► ABC-XYZ Matrix, Safety Stock, ROP, Order Quantities
        │
        ▼
[5. Serving Layer]         app/api.py (FastAPI) & app/dashboard.py (Streamlit + Plotly)
```
