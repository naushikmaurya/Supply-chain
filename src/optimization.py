"""
Stage 5: Optimization layer (prescriptive).

Two complementary optimizers, both operating per SKU-warehouse pair:

1. Service-level-targeted safety stock:
   Given a target CSL (e.g. 95%), back-solve the safety stock needed using
   the classical formula: SS = z * sqrt(LT * sigma_D^2 + D^2 * sigma_LT^2)
   where z is the standard-normal quantile for the target service level.
   This is the standard formula accounting for BOTH demand and lead-time
   uncertainty jointly (not just one or the other).

2. Cost-minimizing safety stock (grid search):
   For each SKU-warehouse, grid-search safety stock levels and pick the one
   minimizing: holding_cost(safety_stock) + expected_stockout_cost(safety_stock)
   using the Monte Carlo simulator from Stage 4 to evaluate each candidate.
   This directly trades off the two costs rather than targeting a fixed CSL.

Output: a reorder policy table with baseline vs. optimized safety stock,
ready for the financial translation layer (Stage 6).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from simulation import simulate_sku_warehouse


def service_level_safety_stock(
    forecast_mean_daily: float,
    forecast_std_daily: float,
    lead_time_mean_days: float,
    lead_time_std_days: float,
    target_csl: float = 0.95,
) -> float:
    """
    SS = z * sqrt(LT * sigma_D^2 + D^2 * sigma_LT^2)
    Standard combined demand+lead-time-uncertainty safety stock formula.
    """
    z = norm.ppf(target_csl)
    variance = (
        lead_time_mean_days * (forecast_std_daily ** 2)
        + (forecast_mean_daily ** 2) * (lead_time_std_days ** 2)
    )
    ss = z * np.sqrt(max(variance, 0))
    return float(max(ss, 0))


def cost_minimizing_safety_stock(
    forecast_mean_daily: float,
    forecast_std_daily: float,
    lead_time_mean_days: float,
    lead_time_std_days: float,
    reorder_point_base: float,
    unit_cost: float,
    margin_pct: float,
    holding_cost_pct_per_year: float,
    current_safety_stock: float = None,
    lead_time_cycles_per_year: float = 52.0,
    ss_grid: np.ndarray = None,
    n_sims: int = 1500,
    rng: np.random.Generator = None,
) -> dict:
    """
    Grid-search safety stock to minimize (holding cost + expected stockout cost)
    per lead-time review cycle, using the Monte Carlo simulator to evaluate
    stockout probability/units at each candidate safety-stock level.

    The current/baseline safety stock is always injected into the grid as a
    candidate, so the search can never recommend a policy that performs worse
    than doing nothing -- a standard "no-regret vs. status quo" guarantee for
    any real-world optimizer.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if ss_grid is None:
        max_ss = max(forecast_mean_daily * lead_time_mean_days * 3, 10)
        ss_grid = np.linspace(0, max_ss, 30)
    if current_safety_stock is not None:
        ss_grid = np.unique(np.append(ss_grid, current_safety_stock))

    holding_cost_per_unit_per_cycle = (
        unit_cost * holding_cost_pct_per_year / lead_time_cycles_per_year
    )
    stockout_cost_per_unit = unit_cost * margin_pct  # lost margin on unmet demand

    best = None
    for ss in ss_grid:
        policy = reorder_point_base + ss
        sim = simulate_sku_warehouse(
            forecast_mean_daily, forecast_std_daily,
            lead_time_mean_days, lead_time_std_days,
            current_stock_policy=policy, n_sims=n_sims, rng=rng,
        )
        holding_cost = ss * holding_cost_per_unit_per_cycle
        stockout_cost = sim["expected_stockout_units"] * stockout_cost_per_unit
        total_cost = holding_cost + stockout_cost

        if best is None or total_cost < best["total_cost"]:
            best = {
                "optimal_safety_stock": float(ss),
                "total_cost": float(total_cost),
                "holding_cost": float(holding_cost),
                "stockout_cost": float(stockout_cost),
                "p_stockout_at_optimum": sim["p_stockout"],
            }
    return best


def build_optimization_table(
    forecast_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    target_csl: float = 0.95,
    seed: int = 11,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    merged = forecast_df.merge(
        skus_df[["sku_id", "lead_time_mean_days", "lead_time_std_days", "unit_cost",
                  "margin_pct", "holding_cost_pct_per_year"]],
        on="sku_id", how="left",
    ).merge(
        inventory_df[["sku_id", "warehouse_id", "reorder_point", "safety_stock", "quantity_on_hand"]],
        on=["sku_id", "warehouse_id"], how="left",
    )

    rows = []
    for _, r in merged.iterrows():
        base_rop = r.reorder_point - r.safety_stock  # pure lead-time-demand component

        sl_ss = service_level_safety_stock(
            r.forecast_mean_daily, r.forecast_std_daily,
            r.lead_time_mean_days, r.lead_time_std_days, target_csl=target_csl,
        )
        cost_opt = cost_minimizing_safety_stock(
            r.forecast_mean_daily, r.forecast_std_daily,
            r.lead_time_mean_days, r.lead_time_std_days,
            reorder_point_base=base_rop,
            unit_cost=r.unit_cost, margin_pct=r.margin_pct,
            holding_cost_pct_per_year=r.holding_cost_pct_per_year,
            current_safety_stock=r.safety_stock,
            rng=rng,
        )

        # Also evaluate cost AT the baseline safety stock under the identical
        # simulation conditions, so baseline vs. optimized costs are computed
        # on a like-for-like basis (same n_sims, same rng stream position family).
        baseline_eval = simulate_sku_warehouse(
            r.forecast_mean_daily, r.forecast_std_daily,
            r.lead_time_mean_days, r.lead_time_std_days,
            current_stock_policy=base_rop + r.safety_stock,
            n_sims=1500, rng=rng,
        )
        holding_cost_per_unit_per_cycle = r.unit_cost * r.holding_cost_pct_per_year / 52.0
        baseline_holding_cost = r.safety_stock * holding_cost_per_unit_per_cycle
        baseline_stockout_cost = baseline_eval["expected_stockout_units"] * r.unit_cost * r.margin_pct
        baseline_total_cost = baseline_holding_cost + baseline_stockout_cost

        rows.append({
            "sku_id": r.sku_id,
            "warehouse_id": r.warehouse_id,
            "baseline_safety_stock": r.safety_stock,
            "baseline_total_cost_per_cycle": round(baseline_total_cost, 2),
            "baseline_p_stockout": round(baseline_eval["p_stockout"], 4),
            "service_target_safety_stock": round(sl_ss, 2),
            "cost_optimal_safety_stock": round(cost_opt["optimal_safety_stock"], 2),
            "cost_optimal_total_cost_per_cycle": round(cost_opt["total_cost"], 2),
            "cost_optimal_p_stockout": round(cost_opt["p_stockout_at_optimum"], 4),
            "base_reorder_point": round(base_rop, 2),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from db import get_connection
    import time

    conn = get_connection()
    forecast_df = pd.read_csv("../outputs/forecast_table.csv")
    skus_df = pd.read_sql("SELECT * FROM skus", conn)
    inventory_df = pd.read_sql("SELECT * FROM inventory", conn)

    t0 = time.time()
    opt_df = build_optimization_table(forecast_df, skus_df, inventory_df, target_csl=0.95)
    elapsed = time.time() - t0
    opt_df.to_csv("../outputs/optimization_table.csv", index=False)

    print(f"Optimized {len(opt_df):,} SKU-warehouse pairs in {elapsed:.1f}s")
    print(f"\nBaseline vs optimized safety stock (fleet totals):")
    print(f"  Baseline total safety stock:       {opt_df.baseline_safety_stock.sum():,.0f} units")
    print(f"  Cost-optimal total safety stock:   {opt_df.cost_optimal_safety_stock.sum():,.0f} units")
    pct_change = (opt_df.cost_optimal_safety_stock.sum() - opt_df.baseline_safety_stock.sum()) / opt_df.baseline_safety_stock.sum()
    print(f"  Change: {pct_change:+.1%}")
    print(f"  Mean P(stockout) at cost-optimal policy: {opt_df.cost_optimal_p_stockout.mean():.2%}")

    print("\nSample optimized policies:")
    print(opt_df.sample(8, random_state=2).to_string(index=False))
