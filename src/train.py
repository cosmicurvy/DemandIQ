import json
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from evaluate import evaluate_predictions, time_based_split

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
                     params: dict, model_name) -> lgb.LGBMRegressor:
    """Train a LightGBM regressor with early stopping callbacks."""

    model = lgb.LGBMRegressor(**params)

    model.fit(X_train, y_train, eval_X = X_val, eval_y = y_val, 
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True),
                         lgb.log_evaluation(period=100)])
    
    return model

def run_training_pipeline(features_path, models_dir, val_preds_path, val_days=15, tune_days=15):
    df = pd.read_parquet(features_path)
    for col in CAT_COLS:
        df[col] = df[col].astype("category")
    fit_df, val_df = time_based_split(df, val_days=val_days)       # August: final exam
    sub_df, tune_df = time_based_split(fit_df, val_days=tune_days)  # July: picks tree count
    X_sub, y_sub, X_tune, y_tune, cols = prepare_xy(sub_df, tune_df)

    models_dir.mkdir(parents=True, exist_ok=True)
    val_preds_path.parent.mkdir(parents=True, exist_ok=True)
    (models_dir / "feature_cols.json").write_text(json.dumps(cols, indent=2), encoding="utf-8")

    base = {"n_estimators": 3000, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 50,
            "random_state": 42, "n_jobs": -1}
    configs = {"point": {**base, "objective": "regression", "metric": "rmse"},
               "p90": {**base, "objective": "quantile", "alpha": 0.90, "metric": "quantile"}}

    mlflow.set_experiment("retail-demand-forecasting")
    preds = {}
    for name, params in configs.items():
        with mlflow.start_run(run_name=f"lgbm_{name}"):
            n = train_lgbm_model(X_sub, y_sub, X_tune, y_tune, params, name).best_iteration_
            params = {**params, "n_estimators": n}
            mlflow.log_params(params)
            # backtest model: never sees August
            backtest = lgb.LGBMRegressor(**params).fit(fit_df[cols], fit_df["sales_log"])
            preds[name] = np.clip(np.expm1(backtest.predict(val_df[cols])), 0, None)
            # final model: all data, used for future forecasts
            final = lgb.LGBMRegressor(**params).fit(df[cols], df["sales_log"])
            joblib.dump(final, models_dir / f"lgbm_{name}.joblib")
            if name == "point":
                pd.DataFrame({"feature": cols,
                              "importance_gain": final.booster_.feature_importance("gain")}
                             ).sort_values("importance_gain", ascending=False
                             ).to_csv(models_dir / "feature_importance.csv", index=False)

    actual = val_df["sales"].values
    preds["p90"] = np.maximum(preds["p90"], preds["point"])
    metrics = evaluate_predictions(actual, preds["point"], "LightGBM Point")
    coverage = float(np.mean(actual <= preds["p90"]) * 100)
  
    with mlflow.start_run(run_name="backtest_metrics"):
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "model"})
        mlflow.log_metric("p90_coverage_pct", coverage)

    out = val_df[["date", "store_nbr", "family", "city", "type", "cluster", "onpromotion", "sales"]].copy()
    out["pred_sales"] = preds["point"].astype("float32")
    out["pred_p90"] = preds["p90"].astype("float32")
    out.to_parquet(val_preds_path, index=False)

if __name__ == "__main__":
    FEATURES_FILE = Path("data/processed/features.parquet")
    MODELS_DIR = Path("models")
    VAL_PREDS_FILE = Path("data/processed/val_predictions.parquet")

    run_training_pipeline(features_path=FEATURES_FILE, models_dir=MODELS_DIR,
                          val_preds_path=VAL_PREDS_FILE, val_days=15)