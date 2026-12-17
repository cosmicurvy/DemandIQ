import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# allow importing from src/ when running from project root
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.inventory import calculate_single_item_policy

PREDS_PATH = BASE_DIR / "data" / "processed" / "val_predictions.parquet"
PLAN_PATH = BASE_DIR / "data" / "processed" / "inventory_plan.parquet"

app = FastAPI(
    title="Retail Demand Forecasting & Inventory Optimization API",
    description="Serves 15-day LightGBM demand forecasts (Point + P90) and inventory restocking recommendations.",
    version="1.0.0")

# Load Parquet files once at startup
preds_df = pd.read_parquet(PREDS_PATH)
preds_df["date"] = pd.to_datetime(preds_df["date"])
plan_df = pd.read_parquet(PLAN_PATH)

class SimulationRequest(BaseModel):
    store_nbr: int = Field(..., ge=1, le=54, description="Store ID (1 to 54)")
    family: str = Field(..., description="Product family name, e.g., BEVERAGES")
    lead_time_days: int = Field(5, ge=1, le=30, description="Supplier lead time in days")
    review_period_days: int = Field(7, ge=1, le=30, description="Order review cycle in days")
    service_level: float = Field(0.95, description="Target service level (0.90, 0.95, 0.98, 0.99)")
    current_stock: float = Field(..., ge=0.0, description="Current on-hand inventory units")

@app.get("/health")
def health_check():
    """Verify API status and loaded data row counts."""
    return {
        "status": "healthy",
        "forecast_rows": int(len(preds_df)),
        "inventory_pairs": int(len(plan_df)),
    }


@app.get("/summary")
def get_summary():
    """Return high-level forecasting accuracy and inventory health metrics."""
    y_true = preds_df["sales"].values
    y_pred = np.clip(preds_df["pred_sales"].values, 0.0, None)

    rmsle = float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100.0)

    return {
        "total_forecast_15d_units": round(float(plan_df["total_forecast_15d"].sum()), 1),
        "total_actual_15d_units": round(float(plan_df["total_actual_15d"].sum()), 1),
        "validation_rmsle": round(rmsle, 4),
        "validation_wape_pct": round(wape, 2),
        "total_recommended_order_units": int(plan_df["recommended_order_qty"].sum()),
        "stock_status_counts": plan_df["stock_status"].value_counts().to_dict(),
        "abc_class_counts": plan_df["abc_class"].value_counts().to_dict()
    }

@app.get("/forecast")
def get_forecast(store_nbr: int = Query(..., ge=1, le=54),
                 family: str = Query(..., description="Exact product family name")):
    """Return the 15-day daily forecast (Point + P90) for a store and product family."""
    subset = preds_df[(preds_df["store_nbr"] == store_nbr) 
                      & (preds_df["family"].str.upper() == family.upper())].sort_values("date")

    if subset.empty:
        raise HTTPException(status_code=404,
                            detail=f"No forecast found for store_nbr={store_nbr}, family='{family}'.")

    records = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "actual_sales": round(float(row["sales"]), 2),
            "pred_sales": round(float(row["pred_sales"]), 2),
            "pred_p90": round(float(row["pred_p90"]), 2),
            "onpromotion": int(row["onpromotion"]),
        } for _, row in subset.iterrows()]

    return {
        "store_nbr": store_nbr,
        "family": str(subset["family"].iloc[0]),
        "city": str(subset["city"].iloc[0]),
        "store_type": str(subset["type"].iloc[0]),
        "daily_forecast": records,
    }

@app.get("/inventory-plan")
def get_inventory_plan(store_nbr: Optional[int] = Query(None, ge=1, le=54),
                       abc_class: Optional[str] = Query(None, description="A, B, or C"),
                       stock_status: Optional[str] = Query(None, description="STOCKOUT_RISK, REORDER_SOON, HEALTHY, OVERSTOCK"),
                       limit: int = Query(50, ge=1, le=500)):
    """Return filtered store-family inventory recommendations."""
    df = plan_df.copy()

    if store_nbr is not None:
        df = df[df["store_nbr"] == store_nbr]
    if abc_class:
        df = df[df["abc_class"] == abc_class.upper()]
    if stock_status:
        df = df[df["stock_status"] == stock_status.upper()]

    df = df.sort_values("recommended_order_qty", ascending=False).head(limit)

    cols = ["store_nbr", "family", "city", "abc_xyz", "avg_daily_demand", "safety_stock", "reorder_point",
            "target_stock_level", "current_stock","recommended_order_qty", "days_of_supply", "stock_status"]
    return {
        "count": int(len(df)),
        "items": df[cols].to_dict(orient="records"),
    }


@app.post("/simulate")
def simulate_inventory(req: SimulationRequest):
    """Recalculate Safety Stock, ROP, and Order Qty using custom business assumptions."""
    row = plan_df[(plan_df["store_nbr"] == req.store_nbr)
                  & (plan_df["family"].str.upper() == req.family.upper())]

    if row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Item not found for store_nbr={req.store_nbr}, family='{req.family}'.",
        )

    item = row.iloc[0]
    policy = calculate_single_item_policy(
        avg_daily_demand=float(item["avg_daily_demand"]),
        avg_daily_p90=float(item["avg_daily_p90"]),
        current_stock=req.current_stock,
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        service_level=req.service_level,
    )

    return {
        "store_nbr": req.store_nbr,
        "family": str(item["family"]),
        "abc_xyz": str(item["abc_xyz"]),
        "avg_daily_demand": float(item["avg_daily_demand"]),
        "avg_daily_p90": float(item["avg_daily_p90"]),
        "policy": policy,
    }