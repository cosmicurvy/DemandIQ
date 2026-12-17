import logging
from pathlib import Path

import numpy as np
import pandas as pd

# Configure clean logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

def clean_oil(oil_path: Path) -> pd.DataFrame:
    """Reindex oil prices to every calendar day and fill missing values."""
    logger.info("Loading and cleaning oil.csv...")
    oil = pd.read_csv(oil_path, parse_dates=["date"])

    full_date_range = pd.date_range(oil["date"].min(), oil["date"].max(), freq="D")
    oil = (oil.set_index("date").reindex(full_date_range).rename_axis("date").reset_index())

    # Linear interpolation for weekends/holidays, bfill for 2013-01-01 NaN
    oil["dcoilwtico"] = (oil["dcoilwtico"].interpolate(method="linear").bfill().ffill().astype("float32"))

    return oil

def clean_holidays(holidays_path: Path) -> tuple:
    """Clean holidays and split by National, Regional, and Local levels."""
    logger.info("Loading and cleaning holidays_events.csv...")
    hol = pd.read_csv(holidays_path, parse_dates=["date"])

    # Capture the 31-day April-May 2016 earthquake period
    earthquake_dates = set(hol.loc[hol["description"].str.contains("Terremoto", case=False, na=False),"date"])

    # Drop original dates of transferred holidays (keep the actual Transfer date)
    hol = hol[hol["transferred"] == False].copy()

    holiday_types = ["Holiday", "Transfer", "Additional", "Bridge"]

    # National-level date sets
    nat = hol[hol["locale"] == "National"]
    nat_holiday_dates = set(nat.loc[nat["type"].isin(holiday_types), "date"])
    nat_workday_dates = set(nat.loc[nat["type"] == "Work Day", "date"])
    nat_event_dates = set(nat.loc[nat["type"] == "Event", "date"])

    # Regional holidays (matches stores['state'])
    reg_df = (hol[(hol["locale"] == "Regional") & (hol["type"].isin(holiday_types))]
              [["date", "locale_name"]]
              .drop_duplicates().rename(columns={"locale_name": "state"}))
    
    reg_df["is_regional_holiday"] = np.int8(1)

    # Local holidays (matches stores['city'])
    loc_df = (
        hol[(hol["locale"] == "Local") & (hol["type"].isin(holiday_types))]
        [["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "city"})
    )
    loc_df["is_local_holiday"] = np.int8(1)

    return (nat_holiday_dates, nat_workday_dates, nat_event_dates, earthquake_dates, reg_df, loc_df)

def load_train(train_path: Path) -> pd.DataFrame:
    """Load train.csv with memory-efficient data types."""
    logger.info("Loading train.csv...")
    dtypes = {
        "id": "int32",
        "store_nbr": "int16",
        "family": "category",
        "sales": "float32",
        "onpromotion": "int32",
    }
    train = pd.read_csv(train_path, dtype=dtypes, parse_dates=["date"])
    logger.info(f"Loaded train.csv with {len(train):,} rows.")
    return train

def build_dataset(raw_dir: Path, output_path: Path) -> None:
    """Merge all five datasets into a single cleaned Parquet file."""
    train = load_train(raw_dir / "train.csv")
    initial_rows = len(train)

    stores = pd.read_csv(raw_dir / "stores.csv",
                         dtype={
                             "store_nbr": "int16",
                             "city": "category",
                             "state": "category",
                             "type": "category",
                             "cluster": "int8",
                             })

    transactions = pd.read_csv(raw_dir / "transactions.csv",
                               dtype={"store_nbr": "int16", "transactions": "float32"},
                               parse_dates=["date"])

    oil = clean_oil(raw_dir / "oil.csv")
    (nat_hol_dates, nat_work_dates, nat_event_dates, earthquake_dates, reg_df, loc_df) = clean_holidays(raw_dir / "holidays_events.csv")

    logger.info("Merging stores, oil, transactions, and holidays...")
    df = train.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(transactions, on=["date", "store_nbr"], how="left")

    # Convert state/city temporarily to object for safe merging with holiday tables
    df["state"] = df["state"].astype(str)
    df["city"] = df["city"].astype(str)
    df = df.merge(reg_df, on=["date", "state"], how="left")
    df = df.merge(loc_df, on=["date", "city"], how="left")
    df["state"] = df["state"].astype("category")
    df["city"] = df["city"].astype("category")

    # Add binary holiday and event flags
    df["is_national_holiday"] = df["date"].isin(nat_hol_dates).astype("int8")
    df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype("int8")
    df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype("int8")
    df["is_holiday"] = (
        (df["is_national_holiday"] == 1)
        | (df["is_regional_holiday"] == 1)
        | (df["is_local_holiday"] == 1)
    ).astype("int8")

    df["is_workday"] = df["date"].isin(nat_work_dates).astype("int8")
    df["is_event"] = df["date"].isin(nat_event_dates).astype("int8")
    df["is_earthquake_period"] = df["date"].isin(earthquake_dates).astype("int8")

    # Fill missing transaction days (e.g., closed stores on Jan 1) with 0
    df["transactions"] = df["transactions"].fillna(0).astype("float32")

    # Validate row count to ensure no duplicate explosion happened
    assert len(df) == initial_rows, (f"Row count mismatch! Expected {initial_rows:,}, got {len(df):,}")

    # Sort chronologically by store and product family (important for lag features later)
    logger.info("Sorting data by store_nbr, family, and date...")
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info(
        f"Saved master dataset to {output_path} "
        f"({df.shape[0]:,} rows, {df.shape[1]} columns)."
    )


if __name__ == "__main__":
    RAW_DATA_DIR = Path("data/raw")
    OUTPUT_FILE = Path("data/processed/sales.parquet")
    build_dataset(RAW_DATA_DIR, OUTPUT_FILE)