import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on sys.path so `src.*` imports always work
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.evaluate import evaluate_predictions, time_based_split
from src.features import (
    add_calendar_features,
    add_lagged_transaction_features,
    add_promotion_features,
    add_sales_lag_and_rolling_features,
    filter_late_openings,
)
from src.ingestion import clean_holidays, clean_oil
from src.inventory import calculate_single_item_policy, classify_abc_xyz


# FIXTURES (Small synthetic datasets for fast unit testing)
@pytest.fixture
def sample_sales_df() -> pd.DataFrame:
    """Create 40 days of daily sales for 2 stores and 1 product family."""
    dates = pd.date_range("2017-01-01", periods=40, freq="D")
    rows = []
    for store in [1, 2]:
        for i, d in enumerate(dates):
            # Make Store 2 open late on day 10
            sales = 0.0 if (store == 2 and i < 10) else float(50 + i)
            rows.append(
                {
                    "date": d,
                    "store_nbr": store,
                    "family": "GROCERY I",
                    "sales": sales,
                    "onpromotion": 2 if i % 5 == 0 else 0,
                    "transactions": float(1000 + i * 10),
                }
            )
    return pd.DataFrame(rows)

# DATA INGESTION TESTS
def test_clean_oil_fills_missing_dates_and_nans(tmp_path: Path):
    """clean_oil should create missing weekend dates and leave zero NaNs."""
    oil_csv = tmp_path / "oil.csv"
    pd.DataFrame({"date": ["2013-01-01", "2013-01-02", "2013-01-05"],  # Jan 3 & 4 missing
                  "dcoilwtico": [np.nan, 93.0, 96.0]}).to_csv(oil_csv, index=False)

    cleaned = clean_oil(oil_csv)

    assert len(cleaned) == 5  # Jan 1 to Jan 5 (all 5 calendar days)
    assert cleaned["dcoilwtico"].isna().sum() == 0
    assert cleaned.loc[cleaned["date"] == "2013-01-01", "dcoilwtico"].iloc[0] == pytest.approx(93.0)
    assert cleaned.loc[cleaned["date"] == "2013-01-03", "dcoilwtico"].iloc[0] == pytest.approx(94.0)


def test_clean_holidays_handles_transfers_and_earthquake(tmp_path: Path):
    """clean_holidays should drop transferred=True rows and detect earthquake dates."""
    hol_csv = tmp_path / "holidays_events.csv"
    pd.DataFrame(
        {
            "date": ["2016-05-24", "2016-05-27", "2016-04-16", "2016-07-25"],
            "type": ["Holiday", "Transfer", "Event", "Holiday"],
            "locale": ["National", "National", "National", "Local"],
            "locale_name": ["Ecuador", "Ecuador", "Ecuador", "Guayaquil"],
            "description": [
                "Batalla de Pichincha",
                "Traslado Batalla de Pichincha",
                "Terremoto Manabi",
                "Fundacion de Guayaquil",
            ],
            "transferred": [True, False, False, False],
        }
    ).to_csv(hol_csv, index=False)

    nat_hol, _, _, eq_dates, _, loc_df = clean_holidays(hol_csv)

    # Original transferred date removed; actual transfer date kept
    assert pd.Timestamp("2016-05-24") not in nat_hol
    assert pd.Timestamp("2016-05-27") in nat_hol
    # Earthquake date captured
    assert pd.Timestamp("2016-04-16") in eq_dates
    # Local holiday mapped to city
    assert "city" in loc_df.columns
    assert "Guayaquil" in loc_df["city"].values


# FEATURE ENGINEERING TESTS
def test_filter_late_openings_removes_pre_opening_zeros(sample_sales_df: pd.DataFrame):
    """Pre-opening zero rows for Store 2 (first 10 days) should be removed."""
    filtered = filter_late_openings(sample_sales_df)

    store1_rows = filtered[filtered["store_nbr"] == 1]
    store2_rows = filtered[filtered["store_nbr"] == 2]

    assert len(store1_rows) == 40
    assert len(store2_rows) == 30
    assert store2_rows["date"].min() == pd.Timestamp("2017-01-11")


def test_calendar_features_payday_and_weekend():
    """Verify weekend and payday (15th + month-end) flags."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2017-01-15",  # Sunday & 15th (weekend + payday)
                    "2017-01-31",  # Tuesday & month-end (payday only)
                    "2017-01-10",  # Tuesday (neither)
                ]
            )
        }
    )
    out = add_calendar_features(df)

    assert list(out["is_weekend"]) == [1, 0, 0]
    assert list(out["is_payday"]) == [1, 1, 0]


def test_lagged_transactions_prevents_data_leakage(sample_sales_df: pd.DataFrame):
    """Raw same-day transactions must be dropped and trans_lag_16 shifted safely."""
    out = add_lagged_transaction_features(sample_sales_df)

    assert "transactions" not in out.columns
    assert "trans_lag_16" in out.columns
    assert "trans_roll_mean_7" in out.columns

    # First 16 days for Store 1 must have NaN for trans_lag_16
    s1 = out[out["store_nbr"] == 1].sort_values("date")
    assert s1["trans_lag_16"].iloc[:16].isna().all()
    assert s1["trans_lag_16"].iloc[16] == pytest.approx(1000.0)


def test_sales_lags_and_promotion_features(sample_sales_df: pd.DataFrame):
    """Sales lags should start at lag 16 and promo features should have no nulls."""
    out = add_sales_lag_and_rolling_features(sample_sales_df.copy())
    out = add_promotion_features(out)

    s1 = out[out["store_nbr"] == 1].sort_values("date")
    # Day 17 (index 16) should equal Day 1 sales (50.0)
    assert s1["sales_lag_16"].iloc[16] == pytest.approx(50.0)
    assert s1["sales_lag_16"].iloc[:16].isna().all()
    assert out["promo_roll_sum_7"].isna().sum() == 0
    assert set(out["has_promo"].unique()).issubset({0, 1})

# VALIDATION & METRICS TESTS
def test_time_based_split_has_no_overlap(sample_sales_df: pd.DataFrame):
    """Train dates must strictly precede validation dates with exact val_days."""
    train_df, val_df = time_based_split(sample_sales_df, val_days=15)

    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].nunique() == 15
    assert len(train_df) + len(val_df) == len(sample_sales_df)


def test_evaluate_predictions_handles_negatives_and_perfect_score():
    """Metrics should clip negative predictions safely and return 0 for exact matches."""
    y_true = np.array([0.0, 10.0, 50.0, 100.0])
    perfect = evaluate_predictions(y_true, y_true, model_name="Perfect")
    assert perfect["rmsle"] == 0.0
    assert perfect["wape_pct"] == 0.0
    assert perfect["mae"] == 0.0

    # Negative predictions should not crash RMSLE
    y_pred_neg = np.array([-5.0, 10.0, 50.0, 100.0])
    clipped = evaluate_predictions(y_true, y_pred_neg, model_name="NegativePred")
    assert clipped["rmsle"] == 0.0

# INVENTORY OPTIMIZATION TESTS
def test_classify_abc_xyz_assigns_expected_classes():
    """High-volume steady item should be A-X; tiny erratic item should be C-Z."""
    agg = pd.DataFrame(
        {
            "store_nbr": [1, 1, 1],
            "family": ["GROCERY I", "DAIRY", "BOOKS"],
            "total_forecast_15d": [8000.0, 1600.0, 400.0],
            "avg_daily_demand": [533.3, 106.7, 26.7],
            "std_daily_demand": [20.0, 40.0, 30.0], 
            "std_daily_demand": [20.0, 40.0, 30.0],
            "hist_mean": [533.3, 106.7, 26.7],
            "hist_std": [20.0, 40.0, 30.0],  # CVs: 0.04 (X), 0.37 (Y), 1.12 (Z)
        }
    )
    out = classify_abc_xyz(agg).set_index("family")

    assert out.loc["GROCERY I", "abc_xyz"] == "A-X"
    assert out.loc["DAIRY", "abc_xyz"] == "C-Y" or out.loc["DAIRY", "abc_class"] in {"B", "C"}
    assert out.loc["BOOKS", "abc_xyz"] == "C-Z"


def test_inventory_policy_zero_demand_item():
    """Zero-demand items (like BOOKS) should not divide by zero and should order 0."""
    policy = calculate_single_item_policy(
        avg_daily_demand=0.0,
        avg_daily_p90=0.0,
        current_stock=5.0,
        lead_time_days=5,
        review_period_days=7,
        service_level=0.90,
    )
    assert policy["stock_status"] == "NO_DEMAND"
    assert policy["recommended_order_qty"] == 0
    assert policy["days_of_supply"] == 0.0


def test_inventory_policy_stockout_vs_overstock():
    """Low stock must trigger STOCKOUT_RISK; excess stock must trigger OVERSTOCK."""
    low = calculate_single_item_policy(
        avg_daily_demand=100.0,
        avg_daily_p90=130.0,
        current_stock=200.0,  # 2 days of cover < 5-day lead time
        lead_time_days=5,
        review_period_days=7,
        service_level=0.95,
    )
    assert low["stock_status"] == "STOCKOUT_RISK"
    assert low["recommended_order_qty"] > 0

    high = calculate_single_item_policy(
        avg_daily_demand=100.0,
        avg_daily_p90=130.0,
        current_stock=2500.0,  # Well above 12-day target stock
        lead_time_days=5,
        review_period_days=7,
        service_level=0.95,
    )
    assert high["stock_status"] == "OVERSTOCK"
    assert high["recommended_order_qty"] == 0


def test_inventory_policy_monotonicity():
    """Higher service level or longer lead time must increase Safety Stock and ROP."""
    base = calculate_single_item_policy(100.0, 130.0, 500.0, lead_time_days=5, service_level=0.90)
    high_sl = calculate_single_item_policy(100.0, 130.0, 500.0, lead_time_days=5, service_level=0.99)
    long_lt = calculate_single_item_policy(100.0, 130.0, 500.0, lead_time_days=10, service_level=0.90)

    assert high_sl["safety_stock"] > base["safety_stock"]
    assert high_sl["reorder_point"] > base["reorder_point"]
    assert long_lt["lead_time_demand"] > base["lead_time_demand"]
    assert long_lt["reorder_point"] > base["reorder_point"]


# PROCESSED ARTIFACT CHECKS 
VAL_PREDS_FILE = BASE_DIR / "data" / "processed" / "val_predictions.parquet"
INVENTORY_PLAN_FILE = BASE_DIR / "data" / "processed" / "inventory_plan.parquet"


@pytest.mark.skipif(not VAL_PREDS_FILE.exists(), reason="val_predictions.parquet not generated yet")
def test_val_predictions_artifact_integrity():
    """Saved LightGBM predictions should have no nulls, no negatives, and P90 >= Point."""
    df = pd.read_parquet(VAL_PREDS_FILE)

    assert len(df) > 0
    assert df[["sales", "pred_sales", "pred_p90"]].isna().sum().sum() == 0
    assert (df["pred_sales"] >= 0).all()
    assert (df["pred_p90"] >= df["pred_sales"]).all()


@pytest.mark.skipif(not INVENTORY_PLAN_FILE.exists(), reason="inventory_plan.parquet not generated yet")
def test_inventory_plan_artifact_integrity():
    """Saved inventory plan should have valid statuses and non-negative thresholds."""
    df = pd.read_parquet(INVENTORY_PLAN_FILE)

    assert len(df) == 1782  # 54 stores x 33 families
    assert (df["safety_stock"] >= 0).all()
    assert (df["reorder_point"] >= 0).all()
    assert (df["recommended_order_qty"] >= 0).all()
    valid_statuses = {"STOCKOUT_RISK", "REORDER_SOON", "HEALTHY", "OVERSTOCK", "NO_DEMAND"}
    assert set(df["stock_status"].unique()).issubset(valid_statuses)