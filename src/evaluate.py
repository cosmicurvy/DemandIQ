import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")

logger = logging.getLogger(__name__)

def time_based_split(df: pd.DataFrame, val_days: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labeled feature data chronologically into train and validation sets."""
    max_date = df["date"].max()
    val_start = max_date - pd.Timedelta(days=val_days - 1)

    train_df = df[df["date"] < val_start].copy()
    val_df = df[df["date"] >= val_start].copy()

    logger.info(f"Train: {train_df['date'].min().date()} to {train_df['date'].max().date()} "
                f"({len(train_df):,} rows)")
    
    logger.info(f"Val: {val_df['date'].min().date()} to {val_df['date'].max().date()} "
                f"({len(val_df):,} rows)")
    
    return train_df, val_df


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error (clips negative predictions to 0)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (%)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    total_actual = np.sum(np.abs(y_true))
    if total_actual == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / total_actual * 100.0)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error in sales units."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.mean(np.abs(y_true - y_pred)))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> dict:
    """Compute and log RMSLE, WAPE, and MAE on the validation set."""
    metrics = {
        "model": model_name,
        "rmsle": round(compute_rmsle(y_true, y_pred), 4),
        "wape_pct": round(compute_wape(y_true, y_pred), 2),
        "mae": round(compute_mae(y_true, y_pred), 2)
        }
    
    return metrics


def run_baselines(features_path: Path, val_days: int = 15) -> pd.DataFrame:
    """Run Seasonal Naive and 28-Day Rolling Mean baselines on the validation set."""
    logger.info(f"Loading feature dataset from {features_path}...")
    df = pd.read_parquet(features_path)
    _, val_df = time_based_split(df, val_days=val_days)

    y_true = val_df["sales"].values
    results = []

    # Baseline 1: Seasonal Naive (same weekday 3 weeks ago)
    pred_naive = val_df["sales_lag_21"].fillna(0).values
    results.append(evaluate_predictions(y_true, pred_naive, "Seasonal Naive (Lag 21)"))

    # Baseline 2: 28-Day Rolling Mean
    pred_roll = val_df["sales_roll_mean_28"].fillna(0).values
    results.append(evaluate_predictions(y_true, pred_roll, "Rolling Mean (28-Day)"))

    summary_df = pd.DataFrame(results)
    print("\n--- Validation Baseline Summary ---")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    FEATURES_FILE = Path("data/processed/features.parquet")
    run_baselines(FEATURES_FILE, val_days=15)