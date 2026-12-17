import json
import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from evaluate import evaluate_predictions, time_based_split

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Columns that must NOT be used as input features
DROP_COLS = ["id", "date", "sales", "sales_log"]
CAT_COLS = ["store_nbr", "cluster", "family", "city", "state", "type"]

def prepare_xy(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str]]:
    """Build X and y matrices with proper categorical dtypes for LightGBM."""
    feature_cols = [col for col in train_df.columns if col not in DROP_COLS]

    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()

    for col in CAT_COLS:
        if col in X_train.columns:
            X_train[col] = X_train[col].astype("category")
            X_val[col] = X_val[col].astype("category")

    y_train = train_df["sales_log"]
    y_val = val_df["sales_log"]
    return X_train, y_train, X_val, y_val, feature_cols


def train_lgbm_model(X_train: pd.DataFrame, y_train: pd.Series, 
                     X_val: pd.DataFrame, y_val: pd.Series, 
                     params: dict, model_label: str) -> lgb.LGBMRegressor:
    """Train a LightGBM regressor with early stopping callbacks."""
    logger.info(f"Training {model_label}...")
    model = lgb.LGBMRegressor(**params)

    model.fit(X_train, y_train, eval_X = X_val, eval_y = y_val, 
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True),
                         lgb.log_evaluation(period=100)])
    
    logger.info(f"Finished {model_label}. Best iteration: {model.best_iteration_}")
    return model

def run_training_pipeline(features_path: Path, models_dir: Path,
                          val_preds_path: Path, val_days: int = 15) -> None:
    """Train Point + P90 LightGBM models, log to MLflow, and save artifacts."""
    logger.info(f"Loading features from {features_path}...")
    df = pd.read_parquet(features_path)
    train_df, val_df = time_based_split(df, val_days=val_days)

    X_train, y_train, X_val, y_val, feature_cols = prepare_xy(train_df, val_df)
    y_val_actual = val_df["sales"].values

    models_dir.mkdir(parents=True, exist_ok=True)
    val_preds_path.parent.mkdir(parents=True, exist_ok=True)

    # Save feature column list for API and future test.csv inference
    feature_list_path = models_dir / "feature_cols.json"
    with open(feature_list_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    # Shared hyperparameters (tuned for fast, strong laptop training on ~1.6M rows)
    base_params = {"n_estimators": 1500,
                   "learning_rate": 0.05,
                   "num_leaves": 63,
                   "subsample": 0.8,
                   "subsample_freq": 1,
                   "colsample_bytree": 0.8,
                   "min_child_samples": 50,
                   "random_state": 42,
                   "n_jobs": -1}

    mlflow.set_experiment("retail-demand-forecasting")

    # Train Main Point Forecast Model (Optimizes RMSLE via RMSE on log1p)
    point_params = {**base_params, "objective": "regression", "metric": "rmse"}
    with mlflow.start_run(run_name="lgbm_point_forecast"):
        mlflow.log_params(point_params)
        mlflow.log_param("val_days", val_days)
        mlflow.log_param("num_features", len(feature_cols))

        point_model = train_lgbm_model(X_train, y_train, X_val, y_val, point_params, "LightGBM Point (RMSLE)")

        # Convert log predictions back to original sales scale
        pred_point = np.clip(np.expm1(point_model.predict(X_val)), 0.0, None)
        point_metrics = evaluate_predictions(y_val_actual, pred_point, "LightGBM Point")
        numeric_metrics = {k: v for k, v in point_metrics.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(numeric_metrics)
        mlflow.log_metric("best_iteration", point_model.best_iteration_)

        # Save model and top feature importances
        point_model_path = models_dir / "lgbm_point.joblib"
        joblib.dump(point_model, point_model_path)

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance_gain": point_model.booster_.feature_importance(importance_type="gain"),
        }).sort_values("importance_gain", ascending=False)
        importance_path = models_dir / "feature_importance.csv"
        importance_df.to_csv(importance_path, index=False)

        mlflow.log_artifact(str(point_model_path))
        mlflow.log_artifact(str(importance_path))

        print("\nTop 10 Most Important Features (by Gain):")
        print(importance_df.head(10).to_string(index=False))

    # Train P90 Quantile Model (Upper bound for Safety Stock in Phase 5)
    p90_params = {**base_params, "objective": "quantile", "alpha": 0.90, "metric": "quantile"}

    with mlflow.start_run(run_name="lgbm_p90_quantile"):
        mlflow.log_params(p90_params)

        p90_model = train_lgbm_model(X_train, y_train, X_val, y_val, p90_params, "LightGBM P90 Quantile")

        pred_p90 = np.clip(np.expm1(p90_model.predict(X_val)), 0.0, None)
        # Guarantee upper bound is never below the point forecast
        pred_p90 = np.maximum(pred_p90, pred_point)

        # Empirical coverage should sit close to 90%
        p90_coverage = float(np.mean(y_val_actual <= pred_p90) * 100.0)
        logger.info(f"[Val] LightGBM P90 Empirical Coverage: {p90_coverage:.2f}% (target ~90%)")
        mlflow.log_metric("p90_coverage_pct", round(p90_coverage, 2))
        mlflow.log_metric("best_iteration", p90_model.best_iteration_)

        p90_model_path = models_dir / "lgbm_p90.joblib"
        joblib.dump(p90_model, p90_model_path)
        mlflow.log_artifact(str(p90_model_path))

    # save validation predictions for Inventory Engine & Dashboard
    val_out = val_df[["date", "store_nbr", "family", "city", "type", "cluster", "onpromotion", "sales"]].copy()
    val_out["pred_sales"] = pred_point.astype("float32")
    val_out["pred_p90"] = pred_p90.astype("float32")
    val_out.to_parquet(val_preds_path, index=False, engine="pyarrow")
    logger.info(f"Saved validation predictions to {val_preds_path} ({len(val_out):,} rows).")


if __name__ == "__main__":
    FEATURES_FILE = Path("data/processed/features.parquet")
    MODELS_DIR = Path("models")
    VAL_PREDS_FILE = Path("data/processed/val_predictions.parquet")

    run_training_pipeline(features_path=FEATURES_FILE, models_dir=MODELS_DIR,
                          val_preds_path=VAL_PREDS_FILE, val_days=15)