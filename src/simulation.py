"""
Stage 4: Monte Carlo simulation layer.

This is the layer that was MISSING from the original report (it was named
in the methodology but never executed). It converts risk from a single-point
RPN score into an actual simulated probability distribution:

For each SKU-warehouse pair, over N simulation runs:
  1. Draw a random lead time from Normal(lead_time_mean, lead_time_std)
  2. Draw random daily demand over that lead time window from the fitted
     forecast distribution (Normal(forecast_mean, forecast_std), truncated at 0)
  3. Compare cumulative lead-time demand against current safety-stock policy
  4. Record: stockout (bool), and excess units at review

Aggregating across runs gives:
  - P(stockout) per SKU-warehouse — an actual probability, not a proxy score
  - Expected stockout units (for cost translation in Stage 6)
  - Expected excess stock units
"""

import numpy as np
import pandas as pd


def simulate_sku_warehouse(
    forecast_mean_daily: float,
    forecast_std_daily: float,
    lead_time_mean_days: float,
    lead_time_std_days: float,
    current_stock_policy: float,  # reorder_point + safety_stock, i.e. stock available to cover lead time
    n_sims: int = 2000,
    rng: np.random.Generator = None,
) -> dict:
    """
    Run Monte Carlo simulation for one SKU-warehouse pair.
    Returns P(stockout), expected stockout units, expected excess units,
    and the full stockout-probability distribution summary (percentiles).
    """
    if rng is None:
        rng = np.random.default_rng()

    lead_times = rng.normal(lead_time_mean_days, max(lead_time_std_days, 1e-6), n_sims)
    lead_times = np.clip(lead_times, 0.1, None)

    # Demand over the (random) lead time window: sum of `lead_time` days of
    # forecast-distributed daily demand. Approximate via scaling normal by sqrt(days)
    # (variance of sum of iid days scales linearly -> std scales with sqrt(n)).
    demand_over_lt = rng.normal(
        forecast_mean_daily * lead_times,
        forecast_std_daily * np.sqrt(lead_times),
    )
    demand_over_lt = np.clip(demand_over_lt, 0, None)

    stockout = demand_over_lt > current_stock_policy
    stockout_units = np.clip(demand_over_lt - current_stock_policy, 0, None)
    excess_units = np.clip(current_stock_policy - demand_over_lt, 0, None)

    return {
        "p_stockout": float(stockout.mean()),
        "expected_stockout_units": float(stockout_units.mean()),
        "expected_excess_units": float(excess_units.mean()),
        "demand_over_lt_p50": float(np.percentile(demand_over_lt, 50)),
        "demand_over_lt_p95": float(np.percentile(demand_over_lt, 95)),
        "demand_over_lt_p99": float(np.percentile(demand_over_lt, 99)),
    }


def build_simulation_table(
    forecast_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 7,
) -> pd.DataFrame:
    """
    Run Monte Carlo simulation for every SKU-warehouse pair using the
    forecast table (Stage 3 output) and current inventory policy.
    """
    rng = np.random.default_rng(seed)

    merged = forecast_df.merge(
        skus_df[["sku_id", "lead_time_mean_days", "lead_time_std_days"]], on="sku_id", how="left"
    ).merge(
        inventory_df[["sku_id", "warehouse_id", "reorder_point", "safety_stock", "quantity_on_hand"]],
        on=["sku_id", "warehouse_id"], how="left"
    )

    rows = []
    for _, r in merged.iterrows():
        current_policy = r.reorder_point + r.safety_stock  # total stock available to cover a lead-time window
        result = simulate_sku_warehouse(
            forecast_mean_daily=r.forecast_mean_daily,
            forecast_std_daily=r.forecast_std_daily,
            lead_time_mean_days=r.lead_time_mean_days,
            lead_time_std_days=r.lead_time_std_days,
            current_stock_policy=current_policy,
            n_sims=n_sims,
            rng=rng,
        )
        result.update({
            "sku_id": r.sku_id,
            "warehouse_id": r.warehouse_id,
            "current_safety_stock": r.safety_stock,
            "current_reorder_point": r.reorder_point,
            "quantity_on_hand": r.quantity_on_hand,
        })
        rows.append(result)

    df = pd.DataFrame(rows)
    cols = ["sku_id", "warehouse_id", "current_safety_stock", "current_reorder_point",
            "quantity_on_hand", "p_stockout", "expected_stockout_units",
            "expected_excess_units", "demand_over_lt_p50", "demand_over_lt_p95", "demand_over_lt_p99"]
    return df[cols]


if __name__ == "__main__":
    from db import get_connection
    import time

    conn = get_connection()
    forecast_df = pd.read_csv("../outputs/forecast_table.csv")
    skus_df = pd.read_sql("SELECT * FROM skus", conn)
    inventory_df = pd.read_sql("SELECT * FROM inventory", conn)

    t0 = time.time()
    sim_df = build_simulation_table(forecast_df, skus_df, inventory_df, n_sims=2000)
    elapsed = time.time() - t0

    sim_df.to_csv("../outputs/simulation_table.csv", index=False)

    print(f"Simulated {len(sim_df):,} SKU-warehouse pairs x 2,000 runs each in {elapsed:.1f}s")
    print(f"\nBaseline (current policy) fleet-wide summary:")
    print(f"  Mean P(stockout) across all SKU-warehouse pairs: {sim_df.p_stockout.mean():.1%}")
    print(f"  SKU-warehouse pairs with P(stockout) > 20%: {(sim_df.p_stockout > 0.20).sum():,} "
          f"({(sim_df.p_stockout > 0.20).mean():.1%} of fleet)")
    print(f"  Total expected stockout units (across fleet, per lead-time cycle): "
          f"{sim_df.expected_stockout_units.sum():,.0f}")
    print(f"  Total expected excess units (across fleet): {sim_df.expected_excess_units.sum():,.0f}")

    print("\nTop 10 highest stockout-probability SKU-warehouse pairs:")
    print(sim_df.sort_values("p_stockout", ascending=False).head(10)[
        ["sku_id", "warehouse_id", "p_stockout", "expected_stockout_units", "current_safety_stock"]
    ].to_string(index=False))
