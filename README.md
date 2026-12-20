# DemandIQ - Retail Demand Forecasting & Inventory Optimization System

An end-to-end machine learning and supply chain decision system that forecasts 15-day daily retail demand across **54 stores and 33 product families (1,782 store-SKU pairs)** and converts probabilistic forecasts into actionable **Safety Stock, Reorder Points (ROP), and Purchase Orders**.

---

## Business Problem & Solution

Retailers lose revenue from **stockouts** on fast-moving staples (`BEVERAGES`, `GROCERY I`, `PRODUCE`) while tying up working capital in **overstock** on slow-moving or erratic items (`BOOKS`, `BABY CARE`). 

Instead of maintaining 1,782 separate local statistical models, this system uses a **Global LightGBM architecture** to:
1. **Forecast Point Demand (P50)** and **Upper-Bound Demand (P90)** simultaneously across all stores—even handling cold-start stores (e.g., Store 52) by borrowing strength across store clusters.
2. **Automate Inventory Policy** using ABC-XYZ segmentation and quantile-derived safety buffers.
3. **Serve Real-Time Decisions** through a FastAPI backend and an interactive 3-page Streamlit + Plotly dashboard with a live *What-If* replenishment simulator.

---

## System Architecture

```mermaid
flowchart TD
    %% Styling (readable in both GitHub Light & Dark modes)
    classDef data fill:#1E3A5F,stroke:#5DADE2,stroke-width:1.5px,color:#FFFFFF
    classDef ml fill:#1E4D3B,stroke:#2ECC71,stroke-width:1.5px,color:#FFFFFF
    classDef inv fill:#5C3D1E,stroke:#F39C12,stroke-width:1.5px,color:#FFFFFF
    classDef app fill:#4A235A,stroke:#AF7AC5,stroke-width:1.5px,color:#FFFFFF
    classDef ops fill:#2C3E50,stroke:#95A5A6,stroke-width:1.5px,color:#FFFFFF

    subgraph S1["1. Data & Feature Pipeline"]
        RAW["Raw CSVs<br/>train, test, stores, oil, holidays, transactions"]:::data
        ING["src/ingestion.py<br/>Clean, Merge & Optimize Types"]:::data
        FEAT["src/features.py<br/>Leakage-Free 16-Day Lags, Rolling & Promo Features"]:::data
        RAW --> ING --> FEAT
    end

    subgraph S2["2. Forecasting & Tracking"]
        VAL["src/validation.py<br/>Chronological Split & Baselines"]:::ml
        TRAIN["src/train.py<br/>Global LightGBM: Point + P90 Quantile"]:::ml
        MLF["MLflow Tracking<br/>Metrics, Params & Feature Importance"]:::ops
        MOD["Saved Models<br/>lgbm_point.joblib & lgbm_p90.joblib"]:::ml
        FEAT --> VAL --> TRAIN
        TRAIN --> MLF
        TRAIN --> MOD
    end

    subgraph S3["3. Inference & Inventory Engine"]
        PRED["src/predict.py<br/>Future Forecasts on Unseen test.csv"]:::ml
        INV["src/inventory.py<br/>ABC-XYZ, P90 Safety Stock, ROP & Order Qty"]:::inv
        PARQ["Processed Parquet Outputs<br/>Validation & Future Forecasts + Inventory Plans"]:::data
        MOD --> PRED
        RAW -.-> PRED
        TRAIN --> INV
        PRED --> INV
        INV --> PARQ
    end

    subgraph S4["4. Serving & MLOps"]
        API["FastAPI Backend<br/>app/api.py (REST Endpoints & Simulator)"]:::app
        UI["Streamlit Dashboard<br/>app/dashboard.py (2-Mode Toggle & What-If Sliders)"]:::app
        CI["Docker + GitHub Actions CI<br/>Ruff Linting, Pytest Suite & Image Build"]:::ops
        PARQ --> API
        PARQ --> UI
        CI -.-> API
        CI -.-> UI
    end
```
---

## Dataset

This project uses the **Store Sales – Time Series Forecasting** dataset from **Corporación Favorita**, a large Ecuadorian grocery retailer (publicly available on Kaggle).

Dataset Link: [(https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)]

### Scale & Coverage
* **Granularity:** Daily unit sales across **54 stores × 33 product families = 1,782 time series**.
* **Raw Input Files (6 CSVs):**
  * `train.csv` — Historical daily sales and active promotion counts (`onpromotion`).
  * `test.csv` — Unlabeled 16-day future horizon (`2017-08-16` to `2017-08-31`) used for production inference.
  * `stores.csv` — Store metadata (`city`, `state`, `type`, `cluster`).
  * `oil.csv` — Daily WTI crude oil prices (macroeconomic indicator for Ecuador's oil-dependent economy).
  * `holidays_events.csv` — National, regional, and local holidays, transferred dates, bridge days, and major events.
  * `transactions.csv` — Daily store-level foot traffic (strictly lagged by ≥16 days during feature engineering to prevent data leakage).

### Chronological Split Used
To focus on recent retail patterns while keeping memory usage lean, training uses data from **2015–2017** (after removing pre-opening zero rows):

| Split | Date Range | Duration | Rows | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `2015-01-01` to `2017-07-31` | 943 days | 1,621,554 | Train Global LightGBM Point & P90 models |
| **Validation** | `2017-08-01` to `2017-08-15` | 15 days | 26,730 | Evaluate RMSLE, WAPE, MAE, and P90 coverage |
| **Future Test (`test.csv`)** | `2017-08-16` to `2017-08-31` | 16 days | 28,512 | Generate unseen future forecasts & replenishment orders |

### Key Data Challenges Handled
* **Late-opening stores:** Several stores (such as Store 52, opened April 2017) have long stretches of leading zeros before opening; pre-opening rows are filtered out before training.
* **Sparse / zero-heavy categories:** Slow-moving families like `BOOKS` and `BABY CARE` contain >94% zero-sales days, which is why **RMSLE** and **WAPE** are used instead of MAPE.
* **External shocks & calendar gaps:** Missing weekend prices in `oil.csv` are interpolated, transferred holidays are remapped to actual observed dates, Christmas Day (`Dec 25`) store closures are accounted for, and the **April 2016 Ecuador earthquake** spike is explicitly flagged.
* **Inventory scope note:** The raw dataset does not include real-time warehouse stock or supplier delivery logs. Current on-hand inventory is simulated for batch alerting, and lead time is treated as a configurable fixed input in the What-If Simulator.

--- 

## Model Performance 
All models were evaluated on the same chronological 15-day validation window.

### Point Forecast Benchmark

| Model | Scope | RMSLE | WAPE (%) | MAE (Units) | Best Iteration | Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (Lag 21) | Local Baseline | 0.6371 | 20.06% | 93.32 | — | < 1s |
| Rolling Mean (28-Day) | Local Baseline | 0.5522 | 21.70% | 100.92 | — | < 1s |
| **Global LightGBM (Point)** | **All 1,782 Series** | **0.3918** | **13.99%** | **65.10** | **910** | **34.0s** |

**Key Improvements (Global LightGBM vs. Baselines):**
* **RMSLE:** Reduced by **38.5%** vs. Seasonal Naive (`0.6371 → 0.3918`) and **29.0%** vs. 28-Day Rolling Mean (`0.5522 → 0.3918`).
* **WAPE:** Reduced by **30.3%** vs. Seasonal Naive (`20.06% → 13.99%`) and **35.5%** vs. Rolling Mean (`21.70% → 13.99%`).
* **MAE:** Reduced by **30.2%** vs. Seasonal Naive (`93.32 → 65.10`) and **35.5%** vs. Rolling Mean (`100.92 → 65.10`).

### Upper-Bound Quantile Model (For Safety Stock)

| Model | Target Quantile | Empirical Coverage | Best Iteration | Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **Global LightGBM (P90)** | 90.0% (`alpha=0.90`) | **91.03%** | 1500 | 58.1s |

* Both models used shared core hyperparameters (`learning_rate=0.05`, `num_leaves=63`, `subsample=0.8`, `n_estimators=1500` with early stopping) and were logged locally with **MLflow**.


> **Why Global LightGBM over SARIMA?**  
> Global LightGBM trains across all 1,782 store-family series in 34.0s (Point) and 58.1s (P90). By sharing store metadata, cluster, promotion, and calendar patterns across series, it handles short-history stores (such as Store 52, which lacks a full year of sales) far better than local statistical models like SARIMA, though brand-new Day-1 stores still carry higher initial uncertainty until lag features populate.

---

## Inventory Optimization Methodology

`src/inventory.py` translates daily Point ($\hat{d}$) and P90 ($\hat{d}_{90}$) forecasts into replenishment policies for all **1,782 store-family pairs**:

* **ABC-XYZ Segmentation:**
  * **ABC (Volume):** Class A (top 80% volume — 232 pairs, **98% service level**), Class B (next 15% — 293 pairs, **95% service level**), Class C (bottom 5% — 1,257 pairs, **90% service level**).
  * **XYZ (Volatility):** Classified by Coefficient of Variation ($CV = \sigma / \mu$) into steady (**X**), moderate (**Y**), and erratic (**Z**).
* **Quantile-Based Safety Stock ($SS$):**
  $$SS = Z \times \left(\frac{\hat{d}_{90} - \hat{d}}{1.2816}\right) \times \sqrt{L}$$
* **Reorder Point ($ROP$):**
  $$ROP = (\hat{d} \times L) + SS$$
* **Target Stock Level ($S$) & Recommended Order Quantity ($Q$):**
  $$S = \hat{d} \times (L + R) + SS, \quad Q = \max(0, \; \lceil S - \text{Current Stock} \rceil)$$
  *(where $L$ = supplier lead time in days, $R$ = review period in days, and $Z$ = service-level Z-score)*

---

## Interactive Dashboard & REST API

### Streamlit Dashboard (`app/dashboard.py`)
* **2-Mode Data Toggle:** Switch seamlessly between **Validation (Backtest)** and **Future Forecast (`test.csv`)**.
* **Executive Overview:** Top KPIs, ABC-XYZ portfolio heatmap, stock health breakdown, top 10 urgent stores, and CSV purchase order export.
* **Demand Forecast Explorer:** Interactive Plotly charts displaying Actuals, Point Forecast, P90 safety bands, and daily promotion counts.
* **Inventory What-If Simulator:** Real-time sliders for Lead Time, Review Period, Service Level, and On-Hand Stock.

### FastAPI Endpoints (`app/api.py`)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and loaded dataset row counts |
| `GET` | `/summary` | Overall validation RMSLE, WAPE, and inventory alert counts |
| `GET` | `/forecast` | 15-day daily Point + P90 forecast for a given `store_nbr` & `family` |
| `GET` | `/inventory-plan` | Filterable restock recommendations by store, ABC class, or stock status |
| `POST` | `/simulate` | Recalculate Safety Stock, ROP, and Order Qty for custom business inputs |

---

## How to run?

### 1. Local Setup
```bash
git clone https://github.com/cosmicurvy/DemandIQ
cd https://github.com/cosmicurvy/DemandIQ
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full ML & Inventory Pipeline
Place the raw CSV files inside `data/raw/` and run:
```bash
python src/ingestion.py     # Clean & merge raw tables
python src/features.py      # Generate leakage-free features
python src/validation.py    # Run baseline benchmarks
python src/train.py         # Train LightGBM Point + P90 models (logged to MLflow)
python src/inventory.py     # Generate store-family inventory plan
python src/predict.py       # Run future inference on test.csv
```

### 3. Launch the Dashboard & API
**Option A — Locally:**
```bash
# Terminal 1: Streamlit Dashboard (http://localhost:8501)
streamlit run app/dashboard.py

# Terminal 2: FastAPI Backend (http://127.0.0.1:8000/docs)
uvicorn app.api:app --reload
```

**Option B — With Docker Compose:**
```bash
docker compose up --build
```

### 4. Run Automated Tests
```bash
pytest -v
```
