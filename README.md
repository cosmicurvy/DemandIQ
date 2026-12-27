# DemandIQ: Retail Demand Forecasting & Inventory Optimization

Forecasts daily demand for **1,782 store-product family series** (54 stores × 33 families) and converts the forecasts into safety stock, reorder points and order quantities.

<!-- live demo link  -->

**Tech stack:** Python, LightGBM, pandas, MLflow, FastAPI, Streamlit, Plotly, Docker, GitHub Actions

## Results

15-day holdout (1-15 August 2017), all series:

| Model | RMSLE | WAPE (%) | MAE (units) |
| :--- | :---: | :---: | :---: |
| Seasonal naive (lag 21) | 0.6371 | 20.06 | 93.32 |
| Rolling mean (28-day) | 0.5522 | 21.70 | 100.92 |
| Same weekday, 3-week average | 0.5630 | 18.68 | 86.87 |
| **Global LightGBM** | **0.3926** | **13.58** | **63.15** |

The **P90 forecast** covered **90.65%** of actual sales (target: 90%).

## Key Findings

**Forecasting**
* LightGBM reduced WAPE by **27%** and RMSLE by **29%** against the best baseline on each metric.
* On 30 randomly sampled series, pooled WAPE was **12.51%** for LightGBM, **17.35%** for SARIMA and **21.34%** for seasonal naive. SARIMA was better on some individual series.

**Demand patterns**
* **Promotions:** promoted sales were about **1.4×** non-promoted sales for the same store, family and weekday (2015 onwards). This is an association, not proof of cause.
* **Holidays:** national holidays showed a median lift of about **22%** over comparable days.
* **2016 earthquake:** the affected period showed a median lift of about **11%** over comparable days.
* **Store openings:** pre-opening zeros distort rankings. Store 52 ranks last with them and **7th of 54** without them.
* **Growth:** among stores open since early January 2013, average daily sales nearly doubled from 2013 to 2017.

## Approach

```mermaid
flowchart LR
    A[Raw data] --> B[Cleaning and features] --> C[LightGBM<br/>Point and P90] --> D[Inventory policy] --> E[API and dashboard]
    
```

* **Data:** [Kaggle Store Sales (Corporación Favorita)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), using 2015 onwards for modelling.
* **Features:** calendar, payday, promotion, holiday and oil features, plus sales and transaction lags of at least 16 days.
* **Validation:** time-based. 17-31 July selects the number of trees and August is held out. Final models are then refit on all labelled data to forecast 16-31 August.

## Inventory Policy

Items are grouped by forecast volume (**ABC**) and historical demand variability (**XYZ**). ABC sets the service level: A 98%, B 95%, C 90%.

$$\sigma_f = \frac{\max(0,\ P90 - \hat{d})}{1.2816} \qquad SS = Z\,\sigma_f\sqrt{L+R}$$

$$ROP = \hat{d}L + Z\,\sigma_f\sqrt{L} \qquad Q = \max\left(0,\ \lceil \hat{d}(L+R) + SS - \text{stock} \rceil\right)$$

Defaults: lead time `L` = 5 days, review period `R` = 7 days.

## Application

* **Dashboard:** executive overview, forecast explorer and what-if inventory simulator.
* **API:** `/health`, `/summary`, `/forecast`, `/inventory-plan` and `/simulate`.

## Getting Started

```bash
git clone https://github.com/cosmicurvy/DemandIQ
cd DemandIQ
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To rebuild from scratch, place the Kaggle CSV files in `data/raw/` and run:

```bash
python src/ingestion.py
python src/features.py
python src/train.py
python src/inventory.py
python src/predict.py
```

Launch the application and tests:

```bash
streamlit run app/dashboard.py
uvicorn app.api:app --reload    # docs at http://127.0.0.1:8000/docs
pytest
# or run both services with: docker compose up --build
```

## Project Structure

```
app/         API and dashboard
src/         data, features, training, prediction, inventory
notebooks/   EDA and SARIMA benchmark
tests/       unit tests
models/      trained models
data/        processed datasets
```

## Limitations

* Results come from one 15-day holdout; rolling backtests would be more reliable.
* **Current stock is simulated**, so alerts and order quantities are for demonstration only.
* Stock already on order is ignored.
* Same-day oil price is used, which would not be known for real future dates.
* The API serves saved forecasts rather than running live inference.