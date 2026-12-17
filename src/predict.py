import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Ensure project root is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import (
    add_calendar_features,
    add_lagged_transaction_features,
    add_oil_features,
    add_promotion_features,
    add_sales_lag_and_rolling_features,
    filter_late_openings,
)
from src.ingestion import clean_holidays, clean_oil
from src.inventory import build_inventory_plan

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CAT_COLS = ["store_nbr", "cluster", "family", "city", "state", "type"]

def prepare_test_base(raw_dir: Path) -> pd.DataFrame:
    """Load test.csv and merge stores, oil, and holiday flags."""
    logger.info("Loading and enriching test.csv...")
    test = pd.read_csv(raw_dir / "test.csv",
                       dtype={"id": "int32", 
                              "store_nbr": "int16",
                              "family": "category",
                              "onpromotion": "int32"}, parse_dates=["date"])
    initial_rows = len(test)

    stores = pd.read_csv(raw_dir / "stores.csv",
                         dtype={"store_nbr": "int16",
                                "city": "category",
                                "state": "category",
                                "type": "category",
                                "cluster": "int8"})

    oil = clean_oil(raw_dir / "oil.csv")
    (nat_hol_dates, nat_work_dates,nat_event_dates,earthquake_dates, reg_df, loc_df) = clean_holidays(raw_dir / "holidays_events.csv")

    df = test.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")

    # Merge regional (state) and local (city) holidays safely
    df["state"] = df["state"].astype(str)
    df["city"] = df["city"].astype(str)
    df = df.merge(reg_df, on=["date", "state"], how="left")
    df = df.merge(loc_df, on=["date", "city"], how="left")
    df["state"] = df["state"].astype("category")
    df["city"] = df["city"].astype("category")

    df["is_national_holiday"] = df["date"].isin(nat_hol_dates).astype("int8")
    df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype("int8")
    df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype("int8")
    df["is_holiday"] = ((df["is_national_holiday"] == 1) | (df["is_regional_holiday"] == 1)
                        | (df["is_local_holiday"] == 1)).astype("int8")

    df["is_workday"] = df["date"].isin(nat_work_dates).astype("int8")
    df["is_event"] = df["date"].isin(nat_event_dates).astype("int8")
    df["is_earthquake_period"] = df["date"].isin(earthquake_dates).astype("int8")

    # Unknown future targets & foot traffic
    df["sales"] = np.nan
    df["transactions"] = np.nan

    assert len(df) == initial_rows, f"Row mismatch: expected {initial_rows}, got {len(df)}"
    return df


def run_future_inference(raw_dir: Path, sales_parquet_path: Path, models_dir: Path,
                        future_preds_path: Path, future_plan_path: Path) -> None:
    """Generate Point + P90 forecasts for test.csv and build the future inventory plan."""
    # load cleaned historical sales and keep recent ~400 days (enough for 364-day lags)
    logger.info(f"Loading historical sales from {sales_parquet_path}...")
    hist_df = pd.read_parquet(sales_parquet_path)
    hist_df = filter_late_openings(hist_df)

    last_hist_date = hist_df["date"].max()
    cutoff_date = last_hist_date - pd.Timedelta(days=400)
    hist_recent = hist_df[hist_df["date"] >= cutoff_date].copy()

    # load enriched test.csv and align columns with history
    test_df = prepare_test_base(raw_dir)
    test_df = test_df[hist_recent.columns]

    # combine history + future dates and run the exact Phase 2 feature pipeline
    logger.info("Building lag, rolling, calendar, oil, and promotion features...")
    combined = pd.concat([hist_recent, test_df], ignore_index=True)
    combined = combined.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    combined = add_calendar_features(combined)
    combined = add_oil_features(combined)
    combined = add_lagged_transaction_features(combined)
    combined = add_sales_lag_and_rolling_features(combined)
    combined = add_promotion_features(combined)

    # Keep only future test rows
    future_df = combined[combined["date"] > last_hist_date].copy().reset_index(drop=True)
    logger.info(f"Prepared {len(future_df):,} future rows "
                f"({future_df['date'].min().date()} to {future_df['date'].max().date()}).")

    # Load trained LightGBM models and feature list
    with open(models_dir / "feature_cols.json", "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    point_model = joblib.load(models_dir / "lgbm_point.joblib")
    p90_model = joblib.load(models_dir / "lgbm_p90.joblib")

    X_test = future_df[feature_cols].copy()
    for col in CAT_COLS:
        if col in X_test.columns:
            X_test[col] = X_test[col].astype("category")

    # Predict Point and P90 forecasts (invert log1p and clip negatives to 0)
    logger.info("Running LightGBM Point & P90 inference...")
    pred_point = np.clip(np.expm1(point_model.predict(X_test)), 0.0, None)
    pred_p90 = np.clip(np.expm1(p90_model.predict(X_test)), 0.0, None)
    pred_p90 = np.maximum(pred_p90, pred_point)

    # Save future_forecasts.parquet (matches val_predictions.parquet schema)
    out_cols = ["id", "date", "store_nbr", "family", "city", "type", "cluster", "onpromotion", "sales"]
    out_df = future_df[out_cols].copy()
    out_df["pred_sales"] = pred_point.astype("float32")
    out_df["pred_p90"] = pred_p90.astype("float32")

    future_preds_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(future_preds_path, index=False, engine="pyarrow")
    logger.info(f"Saved future forecasts to {future_preds_path} ({len(out_df):,} rows).")

    # Automatically build the future inventory plan 
    logger.info("Generating future inventory plan...")
    build_inventory_plan(predictions_path=future_preds_path, output_path=future_plan_path, 
                         lead_time_days=5, review_period_days=7)


if __name__ == "__main__":
    run_future_inference(raw_dir=Path("data/raw"),sales_parquet_path=Path("data/processed/sales.parquet"),
                         models_dir=Path("models"),future_preds_path=Path("data/processed/future_forecasts.parquet"),
                         future_plan_path=Path("data/processed/future_inventory_plan.parquet"))