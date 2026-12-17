import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow importing from src/
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.inventory import calculate_single_item_policy

PREDS_PATH =  BASE_DIR / "data" / "processed" / "val_predictions.parquet"
PLAN_PATH = BASE_DIR / "data" / "processed" / "inventory_plan.parquet"
FUTURE_PREDS_PATH = BASE_DIR / "data" / "processed" / "future_forecasts.parquet"
FUTURE_PLAN_PATH = BASE_DIR / "data" / "processed" / "future_inventory_plan.parquet"
IMPORTANCE_PATH = BASE_DIR / "models" / "feature_importance.csv"

STATUS_COLORS = {
    "STOCKOUT_RISK": "#E74C3C",
    "REORDER_SOON": "#F39C12",
    "HEALTHY": "#2ECC71",
    "OVERSTOCK": "#3498DB",
    "NO_DEMAND": "#95A5A6",
}

# Page setup
st.set_page_config(page_title="Retail Demand & Inventory System", page_icon="📦", 
                   layout="wide", initial_sidebar_state="expanded")

# Subtle styling for metric cards
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 14px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True)

@st.cache_data
def load_data(mode: str):
    """Load either Validation or Future Forecast Parquet files."""
    if mode == "Future Forecast (test.csv)":
        preds = pd.read_parquet(FUTURE_PREDS_PATH)
        plan = pd.read_parquet(FUTURE_PLAN_PATH)
    else:
        preds = pd.read_parquet(PREDS_PATH)
        plan = pd.read_parquet(PLAN_PATH)

    preds["date"] = pd.to_datetime(preds["date"])
    importance = (pd.read_csv(IMPORTANCE_PATH) if IMPORTANCE_PATH.exists() else pd.DataFrame())
    return preds, plan, importance

def compute_overall_metrics(preds: pd.DataFrame) -> tuple[float, float, float]:
    """Compute overall RMSLE, WAPE (%), and P90 empirical coverage (%)."""
    y_true = preds["sales"].values
    y_pred = np.clip(preds["pred_sales"].values, 0.0, None)
    y_p90 = preds["pred_p90"].values

    rmsle = float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))
    total_actual = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(y_true - y_pred)) / total_actual * 100.0) if total_actual > 0 else 0.0
    p90_cov = float(np.mean(y_true <= y_p90) * 100.0)
    return rmsle, wape, p90_cov

# Sidebar navigation
st.sidebar.title("📦 DemandIQ")
st.sidebar.caption("Demand Forecasting & Inventory Optimization System")
available_modes = ["Validation (Backtest)"]

if FUTURE_PREDS_PATH.exists() and FUTURE_PLAN_PATH.exists():
    available_modes.append("Future Forecast (test.csv)")

data_mode = st.sidebar.radio("Data Mode", available_modes)

try:
    preds_df, plan_df, importance_df = load_data(data_mode)
except FileNotFoundError as e:
    st.error(f"Required data file not found: {e}. Run src/train.py, src/inventory.py, or src/predict.py first.")
    st.stop()

# True in Validation mode, False in Future Forecast mode
has_actuals = "sales" in preds_df.columns and preds_df["sales"].notna().any()
page = st.sidebar.radio("Navigate",
                        ["Executive Overview",
                         "Demand Forecast Explorer",
                         "Inventory What-If Simulator"])

st.sidebar.divider()
st.sidebar.markdown(
    f"""
    **Forecast Window**
    {preds_df['date'].min().strftime('%Y-%m-%d')} → {preds_df['date'].max().strftime('%Y-%m-%d')}

    **Coverage**
    • {plan_df['store_nbr'].nunique()} Stores
    • {plan_df['family'].nunique()} Product Families
    • {len(plan_df):,} Store-SKU Pairs
    """
)

# EXECUTIVE OVERVIEW
if page == "Executive Overview":
    st.title("Executive Overview")
    st.caption("15-day global LightGBM demand forecast and store-level inventory health.")

    total_forecast = plan_df["total_forecast_15d"].sum()
    stockout_count = int((plan_df["stock_status"] == "STOCKOUT_RISK").sum())
    class_a_stockout = int(((plan_df["abc_class"] == "A") & (plan_df["stock_status"] == "STOCKOUT_RISK")).sum())
    total_order_qty = int(plan_df["recommended_order_qty"].sum())
    horizon_days = preds_df["date"].nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"{horizon_days}-Day Forecast Demand", f"{total_forecast:,.0f} units")

    if has_actuals:
        rmsle, wape, _ = compute_overall_metrics(preds_df)
        c2.metric("Validation RMSLE", f"{rmsle:.4f}", help="Lower is better (Beat 0.5522 baseline)")
        c3.metric("Validation WAPE", f"{wape:.2f}%", help="Weighted Absolute Percentage Error")
    else:
        avg_p90_buffer = float(np.mean(np.maximum(0.0, preds_df["pred_p90"] - preds_df["pred_sales"])))
        c2.metric("Forecast Mode", "Unseen Future", help="Generated from test.csv")
        c3.metric("Avg Daily P90 Buffer", f"+{avg_p90_buffer:,.1f} units", help="Average safety cushion above point forecast")

    c4.metric("Stockout Risk Items", f"{stockout_count:,}", 
              delta=f"{class_a_stockout} in Class A", delta_color="inverse")
    c5.metric("Total Units to Order", f"{total_order_qty:,.0f}")

    # rmsle, wape, p90_cov = compute_overall_metrics(preds_df)
    # total_forecast = plan_df["total_forecast_15d"].sum()
    # stockout_count = int((plan_df["stock_status"] == "STOCKOUT_RISK").sum())
    # class_a_stockout = int(
    #     ((plan_df["abc_class"] == "A") & (plan_df["stock_status"] == "STOCKOUT_RISK")).sum()
    # )
    # total_order_qty = int(plan_df["recommended_order_qty"].sum())

    # # Top KPI row
    # c1, c2, c3, c4, c5 = st.columns(5)
    # c1.metric("15-Day Forecasted Demand", f"{total_forecast:,.0f} units")
    # c2.metric("Validation RMSLE", f"{rmsle:.4f}", help="Lower is better (Beat 0.5522 baseline)")
    # c3.metric("Validation WAPE", f"{wape:.2f}%", help="Weighted Absolute Percentage Error")
    # c4.metric("Stockout Risk Items", f"{stockout_count:,}",
    #           delta=f"{class_a_stockout} in Class A", delta_color="inverse")
    # c5.metric("Total Units to Order", f"{total_order_qty:,.0f}")

    st.divider()

    # Charts Row: ABC-XYZ Heatmap + Stock Status Donut
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("ABC-XYZ Portfolio Matrix")
        matrix = (
            plan_df.pivot_table(
                index="abc_class",
                columns="xyz_class",
                values="store_nbr",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
        )
        fig_heat = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Demand Stability (XYZ)", y="Sales Volume (ABC)", color="Pairs"),
            aspect="auto",
        )
        fig_heat.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_heat, use_container_width=True)

    with col_right:
        st.subheader("Inventory Health Breakdown")
        status_counts = plan_df["stock_status"].value_counts().reset_index()
        status_counts.columns = ["stock_status", "count"]
        fig_pie = px.pie(
            status_counts,
            names="stock_status",
            values="count",
            hole=0.45,
            color="stock_status",
            color_discrete_map=STATUS_COLORS,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Top 10 Stores by Recommended Order Quantity
    st.subheader("Top 10 Stores Requiring Immediate Replenishment")
    store_orders = (
        plan_df.groupby(["store_nbr", "city", "type"], observed=True)
        .agg(
            total_order_qty=("recommended_order_qty", "sum"),
            stockout_items=("stock_status", lambda s: (s == "STOCKOUT_RISK").sum()),
        )
        .reset_index()
        .sort_values("total_order_qty", ascending=False)
        .head(10)
    )
    store_orders["store_label"] = (
        "Store " + store_orders["store_nbr"].astype(str) + " (" + store_orders["city"].astype(str) + ")"
    )
    fig_stores = px.bar(
        store_orders,
        x="store_label",
        y="total_order_qty",
        color="stockout_items",
        color_continuous_scale="Reds",
        labels={
            "store_label": "Store",
            "total_order_qty": "Recommended Order Qty (Units)",
            "stockout_items": "Stockout Alerts",
        },
        text_auto=".2s",
    )
    fig_stores.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_stores, use_container_width=True)

    st.divider()

    # Interactive Action Table with Export
    st.subheader("Replenishment Action Table")
    f1, f2, f3 = st.columns(3)
    sel_abc = f1.multiselect("Filter ABC Class", ["A", "B", "C"], default=["A"])
    sel_status = f2.multiselect(
        "Filter Stock Status",
        ["STOCKOUT_RISK", "REORDER_SOON", "HEALTHY", "OVERSTOCK", "NO_DEMAND"],
        default=["STOCKOUT_RISK"])
    sel_cities = f3.multiselect(
        "Filter City (optional)",
        sorted(plan_df["city"].astype(str).unique().tolist()))

    filtered = plan_df.copy()
    if sel_abc:
        filtered = filtered[filtered["abc_class"].isin(sel_abc)]
    if sel_status:
        filtered = filtered[filtered["stock_status"].isin(sel_status)]
    if sel_cities:
        filtered = filtered[filtered["city"].astype(str).isin(sel_cities)]

    filtered = filtered.sort_values("recommended_order_qty", ascending=False)

    display_cols = ["store_nbr", "city", "family", "abc_xyz", "avg_daily_demand", "safety_stock",
                "reorder_point", "current_stock", "days_of_supply", "recommended_order_qty", "stock_status"]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    csv_export = filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Purchase Orders (CSV)",
        data=csv_export,
        file_name="replenishment_orders.csv",
        mime="text/csv",
    )

    # Optional Model Insights Expander
    if not importance_df.empty:
        with st.expander("View Top 10 LightGBM Feature Importances"):
            top_imp = importance_df.head(10).sort_values("importance_gain", ascending=True)
            fig_imp = px.bar(top_imp, x="importance_gain", y="feature", orientation="h",
                             labels={"importance_gain": "Gain Importance", "feature": "Feature"})
            fig_imp.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_imp, use_container_width=True)

# PAGE 2: DEMAND FORECAST EXPLORER
elif page == "Demand Forecast Explorer":
    st.title("Demand Forecast Explorer")
    st.caption("Inspect 15-day daily forecasts, P90 upper safety bounds, and promotion impact per store and category.")

    # Selectors
    stores_meta = (
        plan_df[["store_nbr", "city", "type"]]
        .drop_duplicates()
        .sort_values("store_nbr")
    )
    store_options = {
        int(r["store_nbr"]): f"Store {int(r['store_nbr'])} — {r['city']} (Type {r['type']})"
        for _, r in stores_meta.iterrows()
    }
    families = sorted(plan_df["family"].astype(str).unique().tolist())

    s1, s2 = st.columns(2)
    selected_store = s1.selectbox(
        "Select Store",
        options=list(store_options.keys()),
        format_func=lambda x: store_options[x],
        index=list(store_options.keys()).index(44) if 44 in store_options else 0,
    )
    selected_family = s2.selectbox(
        "Select Product Family",
        options=families,
        index=families.index("BEVERAGES") if "BEVERAGES" in families else 0,
    )

    item_preds = preds_df[
        (preds_df["store_nbr"] == selected_store)
        & (preds_df["family"].astype(str) == selected_family)
    ].sort_values("date")

    item_plan = plan_df[
        (plan_df["store_nbr"] == selected_store)
        & (plan_df["family"].astype(str) == selected_family)
    ].iloc[0]

    # Item KPIs
    forecast_sum = float(item_preds["pred_sales"].sum())
    p90_sum = float(item_preds["pred_p90"].sum())
    horizon_days = item_preds["date"].nunique()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{horizon_days}-Day Forecast Total", f"{forecast_sum:,.1f} units")

    if has_actuals:
        actual_sum = float(item_preds["sales"].sum())
        item_wape = (
            f"{(np.sum(np.abs(item_preds['sales'] - item_preds['pred_sales'])) / actual_sum * 100):.2f}%"
            if actual_sum > 0 else "N/A")
        
        k2.metric(f"{horizon_days}-Day Actual Total", f"{actual_sum:,.1f} units")
        k3.metric("Item WAPE", item_wape)
    else:
        k2.metric(f"{horizon_days}-Day P90 Ceiling", f"{p90_sum:,.1f} units")
        k3.metric("Status", str(item_plan["stock_status"]))

    k4.metric("ABC-XYZ Class", str(item_plan["abc_xyz"]))

    # actual_sum = float(item_preds["sales"].sum())
    # forecast_sum = float(item_preds["pred_sales"].sum())
    # item_wape = (
    #     f"{(np.sum(np.abs(item_preds['sales'] - item_preds['pred_sales'])) / actual_sum * 100):.2f}%"
    #     if actual_sum > 0
    #     else "N/A"
    # )

    # k1, k2, k3, k4 = st.columns(4)
    # k1.metric("15-Day Forecast Total", f"{forecast_sum:,.1f} units")
    # k2.metric("15-Day Actual Total", f"{actual_sum:,.1f} units")
    # k3.metric("Item WAPE", item_wape)
    # k4.metric("ABC-XYZ Class", str(item_plan["abc_xyz"]))

    # Forecast Line Chart with P90 Shaded Upper Band
    fig = go.Figure()

    # Shaded area between Point Forecast and P90 Upper Bound
    fig.add_trace(
        go.Scatter(
            x=pd.concat([item_preds["date"], item_preds["date"][::-1]]),
            y=pd.concat([item_preds["pred_p90"], item_preds["pred_sales"][::-1]]),
            fill="toself",
            fillcolor="rgba(52, 152, 219, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="P90 Safety Band",
        )
    )

    # P90 Bound Line
    fig.add_trace(
        go.Scatter(
            x=item_preds["date"],
            y=item_preds["pred_p90"],
            mode="lines",
            line=dict(color="#3498DB", width=1.5, dash="dot"),
            name="P90 Forecast (Upper Bound)",
        )
    )

    # Point Forecast Line
    fig.add_trace(
        go.Scatter(
            x=item_preds["date"],
            y=item_preds["pred_sales"],
            mode="lines+markers",
            line=dict(color="#1F77B4", width=3),
            name="Predicted Sales (Point)",
        )
    )

    # Actual Sales Line
    if has_actuals:
        fig.add_trace(
            go.Scatter(x=item_preds["date"],y=item_preds["sales"],mode="lines+markers",
                       line=dict(color="#2ECC71", width=2.5, dash="dash"),
                       name="Actual Sales"))

    fig.update_layout(
        title=f"Store {selected_store} ({item_plan['city']}) — {selected_family} | 15-Day Forecast",
        xaxis_title="Date",
        yaxis_title="Daily Sales (Units)",
        hovermode="x unified",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Daily Promotion Bar Chart
    fig_promo = px.bar(
        item_preds,
        x="date",
        y="onpromotion",
        title="Active Items on Promotion (Daily)",
        labels={"date": "Date", "onpromotion": "Items on Promotion"},
        color_discrete_sequence=["#9B59B6"],
    )
    fig_promo.update_layout(height=240, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_promo, use_container_width=True)

    with st.expander("View Daily Forecast Data Table"):
        if has_actuals:
            table_df = item_preds[["date", "sales", "pred_sales", "pred_p90", "onpromotion"]].copy()
            table_df.columns = ["Date", "Actual Sales", "Point Forecast", "P90 Forecast", "Items on Promo"]
        else:
            table_df = item_preds[["date", "pred_sales", "pred_p90", "onpromotion"]].copy()
            table_df.columns = ["Date", "Point Forecast", "P90 Forecast", "Items on Promo"]

    table_df["date" if "date" in table_df.columns else "Date"] = item_preds["date"].dt.strftime("%Y-%m-%d").values
    st.dataframe(table_df.round(2), use_container_width=True, hide_index=True)


# PAGE 3: INVENTORY WHAT-IF SIMULATOR
elif page == "Inventory What-If Simulator":
    st.title("Inventory What-If Simulator")
    st.caption("Adjust supplier lead time, service level, and on-hand stock to test replenishment policies in real time.")

    stores_meta = (
        plan_df[["store_nbr", "city", "type"]]
        .drop_duplicates()
        .sort_values("store_nbr")
    )
    store_options = {
        int(r["store_nbr"]): f"Store {int(r['store_nbr'])} — {r['city']} (Type {r['type']})"
        for _, r in stores_meta.iterrows()
    }
    families = sorted(plan_df["family"].astype(str).unique().tolist())

    c_sel1, c_sel2 = st.columns(2)
    sim_store = c_sel1.selectbox(
        "Store",
        options=list(store_options.keys()),
        format_func=lambda x: store_options[x],
        index=list(store_options.keys()).index(44) if 44 in store_options else 0,
    )
    sim_family = c_sel2.selectbox(
        "Product Family",
        options=families,
        index=families.index("BEVERAGES") if "BEVERAGES" in families else 0,
    )

    item = plan_df[
        (plan_df["store_nbr"] == sim_store)
        & (plan_df["family"].astype(str) == sim_family)
    ].iloc[0]

    st.divider()

    # Two-column layout: Controls on Left, Live Results on Right
    ctrl_col, res_col = st.columns([1, 2])

    with ctrl_col:
        st.subheader("Business Parameters")
        lead_time = st.slider("Supplier Lead Time (Days)", min_value=1, max_value=14, value=5)
        review_period = st.slider("Order Review Period (Days)", min_value=1, max_value=14, value=7)
        service_level = st.select_slider(
            "Target Service Level",
            options=[0.90, 0.95, 0.98, 0.99],
            value=float(item["service_level"]),
            format_func=lambda x: f"{int(x * 100)}%",
        )
        default_stock = float(item["current_stock"])
        current_stock = st.number_input(
            "Current On-Hand Stock (Units)",
            min_value=0.0,
            value=default_stock,
            step=max(10.0, round(float(item["avg_daily_demand"]) * 0.5, 0)),
        )

        st.info(
            f"**Forecast Baseline**\n\n"
            f"• Class: **{item['abc_xyz']}**\n"
            f"• Avg Daily Demand: **{item['avg_daily_demand']:,.1f}** units\n"
            f"• P90 Daily Demand: **{item['avg_daily_p90']:,.1f}** units"
        )

    # Run real-time policy calculation
    policy = calculate_single_item_policy(
        avg_daily_demand=float(item["avg_daily_demand"]),
        avg_daily_p90=float(item["avg_daily_p90"]),
        current_stock=current_stock,
        lead_time_days=lead_time,
        review_period_days=review_period,
        service_level=service_level,
    )

    with res_col:
        st.subheader("Recommended Replenishment Decision")

        status = policy["stock_status"]
        if status == "STOCKOUT_RISK":
            st.error(
                f"🚨 **STOCKOUT RISK** — Current stock ({policy['current_stock']:,.1f}) is below "
                f"Reorder Point ({policy['reorder_point']:,.1f}). Order **{policy['recommended_order_qty']:,} units** now."
            )
        elif status == "REORDER_SOON":
            st.warning(
                f"⚠️ **REORDER SOON** — Stock is approaching Reorder Point ({policy['reorder_point']:,.1f}). "
                f"Suggested order: **{policy['recommended_order_qty']:,} units**."
            )
        elif status == "OVERSTOCK":
            st.info(
                f"📦 **OVERSTOCK** — Current stock exceeds Target Stock Level ({policy['target_stock_level']:,.1f}). "
                f"No order needed."
            )
        elif status == "NO_DEMAND":
            st.info("ℹ️ **NO DEMAND** — Forecasted demand is 0 units.")
        else:
            st.success(
                f"✅ **HEALTHY** — Inventory covers **{policy['days_of_supply']} days** of demand safely above Reorder Point."
            )

        # KPI Cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Safety Stock", f"{policy['safety_stock']:,.1f}")
        m2.metric("Reorder Point (ROP)", f"{policy['reorder_point']:,.1f}")
        m3.metric("Target Stock Level", f"{policy['target_stock_level']:,.1f}")
        m4.metric("Order Quantity", f"{policy['recommended_order_qty']:,}")

        # Visual Bar Chart comparing Stock vs Thresholds
        levels_df = pd.DataFrame(
            {
                "Metric": [
                    "Safety Stock",
                    "Lead Time Demand",
                    "Reorder Point (ROP)",
                    "Target Stock Level",
                    "Current On-Hand Stock",
                ],
                "Units": [
                    policy["safety_stock"],
                    policy["lead_time_demand"],
                    policy["reorder_point"],
                    policy["target_stock_level"],
                    policy["current_stock"],
                ],
                "Color": [
                    "#95A5A6",
                    "#5DADE2",
                    "#F39C12",
                    "#2E86C1",
                    STATUS_COLORS.get(status, "#2ECC71"),
                ],
            }
        )

        fig_sim = go.Figure(
            go.Bar(
                x=levels_df["Units"],
                y=levels_df["Metric"],
                orientation="h",
                marker_color=levels_df["Color"],
                text=[f"{u:,.1f}" for u in levels_df["Units"]],
                textposition="outside",
            )
        )
        fig_sim.add_vline(
            x=policy["reorder_point"],
            line_dash="dash",
            line_color="#E74C3C",
            annotation_text="ROP Trigger",
            annotation_position="top right",
        )
        fig_sim.update_layout(
            title="Current Stock vs. Calculated Inventory Thresholds",
            xaxis_title="Units",
            yaxis_title="",
            height=340,
            margin=dict(l=10, r=40, t=40, b=10),
        )
        st.plotly_chart(fig_sim, use_container_width=True)