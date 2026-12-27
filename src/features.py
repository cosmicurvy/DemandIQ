from pathlib import Path

import numpy as np
import pandas as pd

FORECAST_HORIZON = 16
MIN_LAG = FORECAST_HORIZON
KEYS = ["store_nbr", "family"]

def filter_late_openings(df):
    """Remove pre-opening zero-sales rows for stores that opened late."""

    first_sale_date = df.loc[df["sales"] > 0].groupby("store_nbr")["date"].min()
    store_open_dates = df["store_nbr"].map(first_sale_date)

    df = df[df["date"] >= store_open_dates].copy()

    return df


def add_calendar_features(df):
    """Add day, month, weekend, and payday indicators."""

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

    oil_daily = df[["date", "dcoilwtico"]].drop_duplicates("date").sort_values("date").copy()

    oil_daily["oil_roll_mean_7"] = oil_daily["dcoilwtico"].rolling(7, min_periods=1).mean().astype("float32")

    oil_daily["oil_roll_mean_14"] = oil_daily["dcoilwtico"].rolling(14, min_periods=1).mean().astype("float32")

    oil_daily["oil_diff_7"] = oil_daily["dcoilwtico"].diff(7).fillna(0).astype("float32")

    return df.merge(oil_daily[["date", "oil_roll_mean_7", "oil_roll_mean_14", "oil_diff_7"]],
                    on="date",
                    how="left"
                    )

def to_wide(df, col):
    """One row per calendar day, one column per store-family."""
    return df.pivot(index="date", columns=KEYS, values=col).asfreq("D")

def attach(df, wide, name):
    long = wide.stack(KEYS, future_stack=True).rename(name).astype("float32").reset_index()
    return df.merge(long, on=["date", *KEYS], how="left")

def add_lagged_transaction_features(df):
    daily = (df.drop_duplicates(["date", "store_nbr"])
             .pivot(index="date", columns="store_nbr", values="transactions").asfreq("D"))
    lag = daily.shift(MIN_LAG)
    features = {"trans_lag_16": lag, "trans_roll_mean_7": lag.rolling(7, min_periods=1).mean()}
    for name, wide in features.items():
        long = wide.stack(future_stack=True).rename(name).astype("float32").reset_index()
        df = df.merge(long, on=["date", "store_nbr"], how="left")
    return df.drop(columns=["transactions"])


def add_sales_lag_and_rolling_features(df):
    sales = to_wide(df, "sales")
    for lag in [16, 21, 28, 35, 364]:
        df = attach(df, sales.shift(lag), f"sales_lag_{lag}")
    safe = sales.shift(MIN_LAG)
    for w in [7, 14, 28]:
        roll = safe.rolling(w, min_periods=1)
        df = attach(df, roll.mean(), f"sales_roll_mean_{w}")
        df = attach(df, roll.std().fillna(0), f"sales_roll_std_{w}")
    return df


def add_promotion_features(df):
    promo = to_wide(df, "onpromotion")
    df["has_promo"] = (df["onpromotion"] > 0).astype("int8")
    df = attach(df, promo.rolling(7, min_periods=1).sum(), "promo_roll_sum_7")
    for lag in [7, 14]:
        df = attach(df, promo.shift(lag), f"promo_lag_{lag}")
        df[f"promo_lag_{lag}"] = df[f"promo_lag_{lag}"].fillna(0).astype("int32")
    return df

def build_features(input_path: Path, output_path: Path, start_date: str = "2015-01-01") -> None:
    """Run the full feature engineering pipeline and save to Parquet."""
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
        df = df[df["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    # Ensure categorical columns stay compact for LightGBM
    for col in ["family", "city", "state", "type"]:
        df[col] = df[col].astype("category")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")


if __name__ == "__main__":
    # Matches the file path used in your EDA notebook
    INPUT_FILE = Path("data/processed/sales.parquet")
    OUTPUT_FILE = Path("data/processed/features.parquet")
    build_features(INPUT_FILE, OUTPUT_FILE, start_date="2015-01-01")