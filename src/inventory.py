from pathlib import Path

import numpy as np
import pandas as pd

# Standard normal Z-scores for common retail service levels
Z_SCORES = {0.90: 1.2816,
            0.95: 1.6449,
            0.98: 2.0537,
            0.99: 2.3263}

# Default service-level policy by ABC volume class
ABC_SERVICE_LEVELS = {
    "A": 0.98,  # Top 80% volume -> tight stockout protection
    "B": 0.95,  # Next 15% volume -> balanced protection
    "C": 0.90,  # Bottom 5% volume -> lean buffer to avoid dead stock
}

P90_Z = 1.2816  # Z-score corresponding to our LightGBM P90 quantile model

def classify_abc_xyz(agg_df: pd.DataFrame) -> pd.DataFrame:
    """Assign ABC (forecast volume) and XYZ (historical variability) classes per store-family."""
    df = agg_df.sort_values("total_forecast_15d", ascending=False).reset_index(drop=True)

    # ABC: cumulative share of forecast units
    total = df["total_forecast_15d"].sum()
    df["cum_volume_pct"] = df["total_forecast_15d"].cumsum() / total * 100 if total > 0 else 100.0
    df["abc_class"] = np.select(
        [df["cum_volume_pct"] <= 80, df["cum_volume_pct"] <= 95], ["A", "B"], default="C"
    )

    # XYZ: how much actual daily sales varied (std / mean)
    cv = df["hist_std"] / df["hist_mean"].where(df["hist_mean"] > 0)
    df["demand_cv"] = cv.round(3).fillna(999.0)
    df["xyz_class"] = np.select([cv <= 0.25, cv <= 0.50], ["X", "Y"], default="Z")

    df["abc_xyz"] = df["abc_class"] + "-" + df["xyz_class"]
    return df


def calculate_single_item_policy(avg_daily_demand: float, avg_daily_p90: float, current_stock: float,
                                 lead_time_days: int = 5, review_period_days: int = 7, service_level: float = 0.95) -> dict:
    """Calculate inventory KPIs for a single (store, family) item (used by API/UI)."""
    z_score = Z_SCORES.get(round(service_level, 2), 1.6449)

    # Derive implied daily demand std from the P90 - Point forecast spread
    daily_p90_buffer = max(0.0, avg_daily_p90 - avg_daily_demand)
    implied_daily_std = daily_p90_buffer / P90_Z

    lead_time_demand = avg_daily_demand * lead_time_days
    reorder_point = lead_time_demand + z_score * implied_daily_std * np.sqrt(lead_time_days)
    safety_stock = z_score * implied_daily_std * np.sqrt(lead_time_days + review_period_days)
    
    # safety_stock = z_score * implied_daily_std * np.sqrt(lead_time_days)
    # reorder_point = lead_time_demand + safety_stock
    target_stock_level = avg_daily_demand * (lead_time_days + review_period_days) + safety_stock
    recommended_order_qty = float(np.ceil(max(0.0, target_stock_level - current_stock)))

    days_of_supply = (
        round(current_stock / avg_daily_demand, 1) if avg_daily_demand > 0 else 0.0
    )

    if avg_daily_demand == 0:
        status = "NO_DEMAND"
    elif current_stock < reorder_point:
        status = "STOCKOUT_RISK"
    elif current_stock <= reorder_point * 1.2:
        status = "REORDER_SOON"
    elif current_stock > target_stock_level * 1.25:
        status = "OVERSTOCK"
    else:
        status = "HEALTHY"

    return {
        "lead_time_days": lead_time_days,
        "review_period_days": review_period_days,
        "service_level": service_level,
        "lead_time_demand": round(float(lead_time_demand), 1),
        "safety_stock": round(float(safety_stock), 1),
        "reorder_point": round(float(reorder_point), 1),
        "target_stock_level": round(float(target_stock_level), 1),
        "current_stock": round(float(current_stock), 1),
        "recommended_order_qty": int(recommended_order_qty),
        "days_of_supply": days_of_supply,
        "stock_status": status,
    }


def build_inventory_plan(predictions_path: Path, output_path: Path, lead_time_days: int = 5, 
                         review_period_days: int = 7, random_seed: int = 42, history_path: Path = Path("data/processed/sales.parquet")) -> pd.DataFrame:
    """Generate store-family inventory plan from 15-day demand forecasts."""
    df = pd.read_parquet(predictions_path)

    # Aggregate 15-day daily forecasts per (store_nbr, family)
    agg = (df.groupby(["store_nbr", "family", "city", "type", "cluster"], observed=True)
           .agg(
               total_forecast_15d=("pred_sales", "sum"),
               avg_daily_demand=("pred_sales", "mean"),
               std_daily_demand=("pred_sales", "std"),
               avg_daily_p90=("pred_p90", "mean"),
               total_actual_15d=("sales", "sum")
               ).reset_index())
    
    agg["std_daily_demand"] = agg["std_daily_demand"].fillna(0.0)
    hist = pd.read_parquet(history_path, columns=["date", "store_nbr", "family", "sales"])
    start = df["date"].min()
    hist = hist[(hist["date"] < start) & (hist["date"] >= start - pd.Timedelta(days=91))]
    stats = (hist.groupby(["store_nbr", "family"], observed=True)["sales"]
         .agg(hist_mean="mean", hist_std="std").reset_index())
    agg = agg.merge(stats, on=["store_nbr", "family"], how="left")
    # Run ABC-XYZ classification
    plan = classify_abc_xyz(agg)

    # Assign service level by ABC class & compute Safety Stock / ROP / Target
    plan["lead_time_days"] = lead_time_days
    plan["review_period_days"] = review_period_days
    plan["service_level"] = plan["abc_class"].map(ABC_SERVICE_LEVELS)
    plan["z_score"] = plan["service_level"].map(Z_SCORES)

    daily_p90_buffer = np.maximum(0.0, plan["avg_daily_p90"] - plan["avg_daily_demand"])
    implied_daily_std = daily_p90_buffer / P90_Z
    buffer = plan["z_score"] * implied_daily_std 
    
    plan["lead_time_demand"] = np.round(plan["avg_daily_demand"] * lead_time_days, 1)
    plan["reorder_point"] = np.round(plan["lead_time_demand"] + buffer * np.sqrt(lead_time_days), 1)
    plan["safety_stock"] = np.round(buffer * np.sqrt(lead_time_days + review_period_days), 1)
    plan["target_stock_level"] = np.round(plan["avg_daily_demand"] * (lead_time_days + review_period_days)
                                          + plan["safety_stock"], 1)

    # Simulate realistic on-hand stock (1.5 to 16 days of cover) for demo alerts
    rng = np.random.default_rng(random_seed)
    sim_days_cover = rng.uniform(1.5, 16.0, size=len(plan))
    plan["current_stock"] = np.round(plan["avg_daily_demand"] * sim_days_cover, 1)

    plan["recommended_order_qty"] = np.ceil(
        np.maximum(0.0, plan["target_stock_level"] - plan["current_stock"])
    ).astype("int32")

    plan["days_of_supply"] = np.where(
        plan["avg_daily_demand"] > 0,
        np.round(plan["current_stock"] / plan["avg_daily_demand"], 1),
        0.0)

    # Assign clear stock status flags
    plan["stock_status"] = np.where(
        plan["avg_daily_demand"] == 0,
        "NO_DEMAND",
        np.where(
            plan["current_stock"] < plan["reorder_point"],
            "STOCKOUT_RISK",
            np.where(
                plan["current_stock"] <= plan["reorder_point"] * 1.2,
                "REORDER_SOON",
                np.where(
                    plan["current_stock"] > plan["target_stock_level"] * 1.25,
                    "OVERSTOCK",
                    "HEALTHY",
                ),
            ),
        ),
    )

    # Round demand columns for clean presentation
    for col in ["total_forecast_15d", "avg_daily_demand", "avg_daily_p90", "total_actual_15d"]:
        plan[col] = np.round(plan[col], 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plan.to_parquet(output_path, index=False, engine="pyarrow")

    # Print executive summary
    print("\n--- ABC-XYZ Class Breakdown ---")
    print(plan["abc_xyz"].value_counts().sort_index().to_string())

    print("\n--- Stock Status Alert Summary ---")
    print(plan["stock_status"].value_counts().to_string())

    print("\n--- Top 10 Urgent Restock Alerts (Class A Stockout Risks) ---")
    urgent = plan[(plan["abc_class"] == "A") & (plan["stock_status"] == "STOCKOUT_RISK")].head(10)
    cols = ["store_nbr", "family", "abc_xyz", "avg_daily_demand", "reorder_point",
             "current_stock", "recommended_order_qty"]
    print(urgent[cols].to_string(index=False))

    return plan


if __name__ == "__main__":
    PREDS_FILE = Path("data/processed/val_predictions.parquet")
    PLAN_FILE = Path("data/processed/inventory_plan.parquet")
    build_inventory_plan(PREDS_FILE, PLAN_FILE, lead_time_days=5, review_period_days=7)