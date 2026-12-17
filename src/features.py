import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")

logger = logging.getLogger(__name__)

# Forecast horizon is 15 days -> safe minimum lag is 16 days
FORECAST_HORIZON = 15
MIN_LAG = FORECAST_HORIZON + 1


def filter_late_openings(df):
    """Remove pre-opening zero-sales rows for stores that opened late."""
    logger.info("Filtering pre-opening rows for late-opening stores...")
    first_sale_date = df.loc[df["sales"] > 0].groupby("store_nbr")["date"].min()
    store_open_dates = df["store_nbr"].map(first_sale_date)

    before_rows = len(df)
    df = df[df["date"] >= store_open_dates].copy()
    removed = before_rows - len(df)
    logger.info(f"Removed {removed} pre-opening rows. Remaining: {len(df)}")
    return df


def add_calendar_features(df):
    """Add day, month, weekend, and payday indicators."""
    logger.info("Adding calendar and payday features...")
    df["day_of_week"] = df["date"].dt.day_of_week.astype("int8")
    df["day_of_month"] = df["date"].dt.day.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["year"] = df["date"].dt.year.astype("int16")
    df["day_of_year"] = df["date"].dt.day_of_year.astype("int16")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    # Public sector wages are paid on the 15th and last day of each month
    df["is_payday"] = ((df["day_of_month"] == 15) | (df["date"].dt.is_month_end)).astype("int8")
    
    return df


def add_oil_features(df):
    """Add 7-day and 14-day rolling oil averages and 7-day price change."""
    logger.info("Adding oil price trend features...")

    oil_daily = df[["date", "dcoilwtico"]].drop_duplicates("date").sort_values("date").copy()

    oil_daily["oil_roll_mean_7"] = oil_daily["dcoilwtico"].rolling(7, min_periods=1).mean().astype("float32")

    oil_daily["oil_roll_mean_14"] = oil_daily["dcoilwtico"].rolling(14, min_periods=1).mean().astype("float32")

    oil_daily["oil_diff_7"] = oil_daily["dcoilwtico"].diff(7).fillna(0).astype("float32")

    return df.merge(oil_daily[["date", "oil_roll_mean_7", "oil_roll_mean_14", "oil_diff_7"]],
                    on="date",
                    how="left"
                    )


def add_lagged_transaction_features(df):
    """Add leakage-free store foot traffic features (shifted by MIN_LAG)."""
    logger.info("Adding lagged store transaction features...")
    trans_daily = (df[["date", "store_nbr", "transactions"]].drop_duplicates(["date", "store_nbr"])
                   .sort_values(["store_nbr", "date"]).copy())

    trans_daily["trans_lag_16"] = (trans_daily.groupby("store_nbr")["transactions"]
                                   .shift(MIN_LAG).astype("float32"))
    
    trans_daily["trans_roll_mean_7"] = (trans_daily.groupby("store_nbr")["trans_lag_16"]
                                        .transform(lambda s: s.rolling(7, min_periods=1).mean())
                                        .astype("float32"))

    df = df.merge(trans_daily[["date", "store_nbr", "trans_lag_16", "trans_roll_mean_7"]],
                  on=["date", "store_nbr"],
                  how="left")
    
    # Drop raw same-day transactions to guarantee zero data leakage
    return df.drop(columns=["transactions"])


def add_sales_lag_and_rolling_features(df):
    """Add safe past sales lags and rolling mean/std per (store_nbr, family)."""
    logger.info("Adding sales lag and rolling window features...")
    group_cols = ["store_nbr", "family"]

    lags = [16, 21, 28, 35, 364]
    for lag in lags:
        df[f"sales_lag_{lag}"] = (df.groupby(group_cols, observed=True)["sales"]
                                  .shift(lag).astype("float32"))

    # Rolling windows computed on sales_lag_16 so no future days leak in
    for window in [7, 14, 28]:
        df[f"sales_roll_mean_{window}"] = (
            df.groupby(group_cols, observed=True)["sales_lag_16"]
            .transform(lambda s, w=window: s.rolling(w, min_periods=1).mean())
            .astype("float32")
        )
        df[f"sales_roll_std_{window}"] = (
            df.groupby(group_cols, observed=True)["sales_lag_16"]
            .transform(lambda s, w=window: s.rolling(w, min_periods=1).std())
            .fillna(0)
            .astype("float32")
        )

    return df


def add_promotion_features(df):
    """Add active promotion flag, 7-day rolling promo sum, and promo lags."""
    logger.info("Adding promotion trend features...")
    group_cols = ["store_nbr", "family"]

    df["has_promo"] = (df["onpromotion"] > 0).astype("int8")

    # Future promotions are planned in advance, so same-day rolling sums are valid
    df["promo_roll_sum_7"] = (
        df.groupby(group_cols, observed=True)["onpromotion"]
        .transform(lambda s: s.rolling(7, min_periods=1).sum())
        .astype("float32")
    )
    df["promo_lag_7"] = (
        df.groupby(group_cols, observed=True)["onpromotion"]
        .shift(7)
        .fillna(0)
        .astype("int32")
    )
    df["promo_lag_14"] = (
        df.groupby(group_cols, observed=True)["onpromotion"]
        .shift(14)
        .fillna(0)
        .astype("int32")
    )
    return df


def build_features(input_path: Path, output_path: Path, start_date: str = "2015-01-01") -> None:
    """Run the full feature engineering pipeline and save to Parquet."""
    logger.info(f"Loading cleaned data from {input_path}...")
    df = pd.read_parquet(input_path)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    # Clean late-opening store zeros before creating lags
    df = filter_late_openings(df)

    # Engineer features across full history
    df = add_calendar_features(df)
    df = add_oil_features(df)
    df = add_lagged_transaction_features(df)
    df = add_sales_lag_and_rolling_features(df)
    df = add_promotion_features(df)

    # Log-transformed target for training (handles heavy right skew)
    df["sales_log"] = np.log1p(df["sales"]).astype("float32")

    # filter to clean recent window AFTER computing 364-day lags
    if start_date:
        logger.info(f"Filtering dataset to date >= {start_date}...")
        df = df[df["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    # Ensure categorical columns stay compact for LightGBM
    for col in ["family", "city", "state", "type"]:
        df[col] = df[col].astype("category")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info(f"Saved feature dataset to {output_path} "
                f"({df.shape[0]} rows, {df.shape[1]} columns).")


if __name__ == "__main__":
    # Matches the file path used in your EDA notebook
    INPUT_FILE = Path("data/processed/sales.parquet")
    OUTPUT_FILE = Path("data/processed/features.parquet")
    build_features(INPUT_FILE, OUTPUT_FILE, start_date="2015-01-01")