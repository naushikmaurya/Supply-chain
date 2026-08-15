"""
Stage 7: Interactive dashboard.

Run locally:  streamlit run dashboard/app.py
Deploy:       push repo to GitHub -> share.streamlit.io -> point at this file
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from simulation import simulate_sku_warehouse

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Q-Commerce Inventory Risk Engine", layout="wide")


@st.cache_data
def load_data():
    risk_df = pd.read_csv(OUT / "risk_table.csv")
    forecast_df = pd.read_csv(OUT / "forecast_table.csv")
    sim_df = pd.read_csv(OUT / "simulation_table.csv")
    opt_df = pd.read_csv(OUT / "optimization_table.csv")
    fin_df = pd.read_csv(OUT / "financial_impact_table.csv")
    skus_df = pd.read_csv(ROOT / "data" / "skus.csv")
    warehouses_df = pd.read_csv(ROOT / "data" / "warehouses.csv")
    return risk_df, forecast_df, sim_df, opt_df, fin_df, skus_df, warehouses_df


risk_df, forecast_df, sim_df, opt_df, fin_df, skus_df, warehouses_df = load_data()

st.title("🎯 Q-Commerce Inventory Risk Intelligence System")
st.caption(
    "Risk-based inventory management for quick commerce dark stores — "
    "CSL / RPN risk scoring, demand forecasting, Monte Carlo stockout simulation, "
    "and cost-optimal safety stock policy, with rupee-quantified business impact."
)

# --- Sidebar filters ---
st.sidebar.header("Filters")
categories = sorted(fin_df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
warehouses = sorted(fin_df["warehouse_id"].unique().tolist())
selected_warehouses = st.sidebar.multiselect("Warehouse", warehouses, default=warehouses)

filtered = fin_df[
    fin_df["category"].isin(selected_categories) & fin_df["warehouse_id"].isin(selected_warehouses)
]

# --- Headline KPIs ---
col1, col2, col3, col4 = st.columns(4)
baseline_cost = filtered["baseline_total_cost"].sum()
optimized_cost = filtered["optimized_total_cost"].sum()
savings_annual = filtered["net_savings_annualized"].sum()
pct_reduction = (baseline_cost - optimized_cost) / baseline_cost if baseline_cost > 0 else 0

col1.metric("Baseline cost / cycle", f"₹{baseline_cost:,.0f}")
col2.metric("Optimized cost / cycle", f"₹{optimized_cost:,.0f}", delta=f"-{pct_reduction:.1%}")
col3.metric("Annualized savings", f"₹{savings_annual:,.0f}")
col4.metric(
    "Mean P(stockout): base → opt",
    f"{filtered['cost_optimal_p_stockout'].mean():.1%}",
    delta=f"{(filtered['baseline_p_stockout'].mean() - filtered['cost_optimal_p_stockout'].mean()):.1%} pts",
    delta_color="normal",
)

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "3D Risk Matrix", "Before / After Optimization", "By Category", "SKU Explorer", "🔬 What-If Simulator"
])

# --- Tab 1: 3D Risk Matrix ---
with tab1:
    st.subheader("3D Risk Prioritization Matrix")
    merged = risk_df[risk_df["category"].isin(selected_categories) & risk_df["warehouse_id"].isin(selected_warehouses)]
    fig = px.scatter_3d(
        merged, x="csl", y="pL", z="pD", color="rpn",
        color_continuous_scale="YlOrRd",
        hover_data=["sku_id", "warehouse_id", "category", "stockout_risk"],
        labels={"csl": "Cycle Service Level", "pL": "Lead Time Variability", "pD": "Demand Variability", "rpn": "RPN"},
        height=600,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Darker/redder points = higher Risk Priority Number (more urgent SKU-warehouse pairs).")

    st.subheader("RPN Distribution by Warehouse")
    fig2 = px.box(merged, x="warehouse_id", y="rpn", color="warehouse_id", points="outliers", height=400)
    st.plotly_chart(fig2, use_container_width=True)

# --- Tab 2: Before/After ---
with tab2:
    st.subheader("Baseline vs. Optimized Policy — Cost & Risk")
    c1, c2 = st.columns(2)
    with c1:
        cost_fig = go.Figure(data=[
            go.Bar(name="Baseline", x=["Total cost / cycle"], y=[baseline_cost], marker_color="#EF553B"),
            go.Bar(name="Optimized", x=["Total cost / cycle"], y=[optimized_cost], marker_color="#00CC96"),
        ])
        cost_fig.update_layout(barmode="group", height=400, title="Cost per Replenishment Cycle (₹)")
        st.plotly_chart(cost_fig, use_container_width=True)
    with c2:
        risk_fig = go.Figure(data=[
            go.Bar(name="Baseline", x=["Mean P(stockout)"], y=[filtered["baseline_p_stockout"].mean()], marker_color="#EF553B"),
            go.Bar(name="Optimized", x=["Mean P(stockout)"], y=[filtered["cost_optimal_p_stockout"].mean()], marker_color="#00CC96"),
        ])
        risk_fig.update_layout(barmode="group", height=400, title="Mean Stockout Probability")
        st.plotly_chart(risk_fig, use_container_width=True)

    st.subheader("Safety Stock: Baseline vs. Cost-Optimal (per SKU-warehouse)")
    scatter_fig = px.scatter(
        filtered, x="baseline_safety_stock", y="cost_optimal_safety_stock",
        color="category", hover_data=["sku_id", "warehouse_id"],
        labels={"baseline_safety_stock": "Baseline Safety Stock", "cost_optimal_safety_stock": "Optimized Safety Stock"},
        height=500,
    )
    max_val = max(filtered["baseline_safety_stock"].max(), filtered["cost_optimal_safety_stock"].max())
    scatter_fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
    st.plotly_chart(scatter_fig, use_container_width=True)
    st.caption("Points above the diagonal = optimizer recommends more safety stock (was previously under-protected).")

# --- Tab 3: By category ---
with tab3:
    st.subheader("Savings Opportunity by Category")
    cat_summary = filtered.groupby("category").agg(
        baseline_cost=("baseline_total_cost", "sum"),
        optimized_cost=("optimized_total_cost", "sum"),
        savings_annualized=("net_savings_annualized", "sum"),
    ).reset_index().sort_values("savings_annualized", ascending=False)
    fig3 = px.bar(cat_summary, x="category", y="savings_annualized", color="category", height=450,
                  labels={"savings_annualized": "Annualized Savings (₹)"})
    st.plotly_chart(fig3, use_container_width=True)
    st.dataframe(cat_summary.style.format({"baseline_cost": "₹{:,.0f}", "optimized_cost": "₹{:,.0f}", "savings_annualized": "₹{:,.0f}"}),
                 use_container_width=True)

# --- Tab 4: SKU explorer ---
with tab4:
    st.subheader("SKU-Warehouse Risk & Savings Table")
    top_n = st.slider("Show top N by annualized savings", 10, 200, 30)
    display_df = filtered.sort_values("net_savings_annualized", ascending=False).head(top_n)[
        ["sku_id", "warehouse_id", "category", "baseline_safety_stock", "cost_optimal_safety_stock",
         "baseline_p_stockout", "cost_optimal_p_stockout", "baseline_total_cost", "optimized_total_cost",
         "net_savings_annualized"]
    ]
    st.dataframe(
        display_df.style.format({
            "baseline_p_stockout": "{:.1%}", "cost_optimal_p_stockout": "{:.1%}",
            "baseline_total_cost": "₹{:,.0f}", "optimized_total_cost": "₹{:,.0f}",
            "net_savings_annualized": "₹{:,.0f}",
        }),
        use_container_width=True, height=500,
    )

# --- Tab 5: Live what-if simulator ---
with tab5:
    st.subheader("🔬 Live What-If Stress Test")
    st.caption("Pick a SKU-warehouse pair and stress-test it against a demand or lead-time shock — re-runs Monte Carlo simulation live.")

    sku_options = fin_df[["sku_id", "warehouse_id", "category"]].drop_duplicates()
    sku_options["label"] = sku_options["sku_id"] + " @ " + sku_options["warehouse_id"] + " (" + sku_options["category"] + ")"
    choice = st.selectbox("SKU-warehouse pair", sku_options["label"].tolist())
    sel_sku, sel_wh = choice.split(" @ ")[0], choice.split(" @ ")[1].split(" (")[0]

    fc_row = forecast_df[(forecast_df.sku_id == sel_sku) & (forecast_df.warehouse_id == sel_wh)].iloc[0]
    sku_row = skus_df[skus_df.sku_id == sel_sku].iloc[0]
    opt_row = opt_df[(opt_df.sku_id == sel_sku) & (opt_df.warehouse_id == sel_wh)].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        demand_shock_pct = st.slider("Demand shock (%)", -50, 150, 0, step=5,
                                      help="e.g. festival demand spike, or a slow week")
    with c2:
        lead_time_shock_pct = st.slider("Lead time shock (%)", -50, 200, 0, step=5,
                                         help="e.g. monsoon disruption delaying supplier delivery")

    shocked_mean = fc_row.forecast_mean_daily * (1 + demand_shock_pct / 100)
    shocked_lt_mean = sku_row.lead_time_mean_days * (1 + lead_time_shock_pct / 100)

    rng = np.random.default_rng(123)
    policy_current = opt_row.base_reorder_point + opt_row.baseline_safety_stock
    policy_optimized = opt_row.base_reorder_point + opt_row.cost_optimal_safety_stock

    result_current = simulate_sku_warehouse(
        shocked_mean, fc_row.forecast_std_daily, shocked_lt_mean, sku_row.lead_time_std_days,
        current_stock_policy=policy_current, n_sims=3000, rng=rng,
    )
    result_optimized = simulate_sku_warehouse(
        shocked_mean, fc_row.forecast_std_daily, shocked_lt_mean, sku_row.lead_time_std_days,
        current_stock_policy=policy_optimized, n_sims=3000, rng=rng,
    )

    st.markdown(f"**Scenario:** demand {'+' if demand_shock_pct >= 0 else ''}{demand_shock_pct}%, "
                f"lead time {'+' if lead_time_shock_pct >= 0 else ''}{lead_time_shock_pct}%")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P(stockout) — baseline policy", f"{result_current['p_stockout']:.1%}")
    m2.metric("P(stockout) — optimized policy", f"{result_optimized['p_stockout']:.1%}",
              delta=f"{(result_current['p_stockout'] - result_optimized['p_stockout']):.1%} pts better")
    m3.metric("Expected stockout units — baseline", f"{result_current['expected_stockout_units']:.1f}")
    m4.metric("Expected stockout units — optimized", f"{result_optimized['expected_stockout_units']:.1f}")

    st.info(
        f"Under this scenario, the **optimized policy** (safety stock = "
        f"{opt_row.cost_optimal_safety_stock:.1f} units) keeps stockout probability "
        f"{'lower' if result_optimized['p_stockout'] <= result_current['p_stockout'] else 'higher'} "
        f"than the **baseline policy** (safety stock = {opt_row.baseline_safety_stock:.1f} units)."
    )

st.divider()
st.caption(
    "Methodology: CSL / Lead-Time Variability (pL) / Demand Variability (pD) / RPN -> "
    "Holt-Winters demand forecast -> Monte Carlo stockout simulation (2,000+ runs/SKU) -> "
    "cost-minimizing safety stock grid search -> ₹ business impact translation."
)
