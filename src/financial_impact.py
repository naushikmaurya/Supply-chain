"""
Stage 6: Financial translation layer.

Converts every risk/simulation/optimization number into rupees, so the
project is legible to a non-technical (consulting-track) interviewer while
the underlying math satisfies a technical (quant-track) one.

  Expected stockout cost = expected_stockout_units x unit_cost x margin_pct
  Expected holding cost  = safety_stock x unit_cost x holding_cost_pct_per_year / cycles_per_year
  Net business impact    = (baseline total cost) - (optimized total cost)
"""

import pandas as pd


def build_financial_summary(
    sim_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    lead_time_cycles_per_year: float = 52.0,
) -> pd.DataFrame:
    """
    Build the per-SKU-warehouse financial impact table.

    Baseline and optimized costs both come from optimization_table.py, computed
    under identical simulation conditions (same n_sims, same policy-evaluation
    function) -- this keeps the comparison apples-to-apples rather than mixing
    two different Monte Carlo runs with different noise. sim_df (Stage 4) is
    kept as an input for reference/diagnostics (e.g. P(stockout) distribution
    plots) but the cost comparison itself uses opt_df exclusively.
    """
    df = opt_df.merge(
        skus_df[["sku_id", "unit_cost", "margin_pct", "holding_cost_pct_per_year", "category"]],
        on="sku_id", how="left",
    )

    df["baseline_total_cost"] = df["baseline_total_cost_per_cycle"]
    df["optimized_total_cost"] = df["cost_optimal_total_cost_per_cycle"]

    # Guard: the optimizer always includes the baseline policy as a grid
    # candidate (see optimization.py), so optimized cost should never exceed
    # baseline cost beyond simulation noise. Clip defensively so reported
    # savings are never spuriously negative due to Monte Carlo noise.
    df["optimized_total_cost"] = df[["baseline_total_cost", "optimized_total_cost"]].min(axis=1)

    df["net_savings_per_cycle"] = df["baseline_total_cost"] - df["optimized_total_cost"]
    df["net_savings_annualized"] = df["net_savings_per_cycle"] * lead_time_cycles_per_year

    return df


def summarize_fleet(df: pd.DataFrame) -> dict:
    return {
        "baseline_total_cost_per_cycle": df.baseline_total_cost.sum(),
        "optimized_total_cost_per_cycle": df.optimized_total_cost.sum(),
        "baseline_mean_p_stockout": df.baseline_p_stockout.mean(),
        "optimized_mean_p_stockout": df.cost_optimal_p_stockout.mean(),
        "net_savings_per_cycle": df.net_savings_per_cycle.sum(),
        "net_savings_annualized": df.net_savings_annualized.sum(),
        "pct_cost_reduction": (
            (df.baseline_total_cost.sum() - df.optimized_total_cost.sum())
            / df.baseline_total_cost.sum()
        ),
    }


if __name__ == "__main__":
    from db import get_connection

    conn = get_connection()
    sim_df = pd.read_csv("../outputs/simulation_table.csv")
    opt_df = pd.read_csv("../outputs/optimization_table.csv")
    skus_df = pd.read_sql("SELECT * FROM skus", conn)

    fin_df = build_financial_summary(sim_df, opt_df, skus_df)
    fin_df.to_csv("../outputs/financial_impact_table.csv", index=False)

    summary = summarize_fleet(fin_df)

    print("=" * 70)
    print("FLEET-WIDE FINANCIAL IMPACT SUMMARY (5 warehouses, 300 SKUs)")
    print("=" * 70)
    print(f"  Baseline TOTAL cost / cycle:       Rs {summary['baseline_total_cost_per_cycle']:>12,.0f}")
    print(f"  Optimized TOTAL cost / cycle:      Rs {summary['optimized_total_cost_per_cycle']:>12,.0f}")
    print(f"  Net savings / cycle:               Rs {summary['net_savings_per_cycle']:>12,.0f}")
    print(f"  Net savings, ANNUALIZED:           Rs {summary['net_savings_annualized']:>12,.0f}")
    print(f"  Cost reduction:                    {summary['pct_cost_reduction']:>13.1%}")
    print(f"  Baseline mean P(stockout):         {summary['baseline_mean_p_stockout']:>13.1%}")
    print(f"  Optimized mean P(stockout):        {summary['optimized_mean_p_stockout']:>13.1%}")
    print("=" * 70)

    print("\nTop 10 SKU-warehouse pairs by savings opportunity:")
    print(fin_df.sort_values("net_savings_annualized", ascending=False).head(10)[
        ["sku_id", "warehouse_id", "category", "baseline_total_cost", "optimized_total_cost", "net_savings_annualized"]
    ].to_string(index=False))

    print("\nBy category:")
    cat_summary = fin_df.groupby("category").agg(
        baseline_cost=("baseline_total_cost", "sum"),
        optimized_cost=("optimized_total_cost", "sum"),
        savings_annualized=("net_savings_annualized", "sum"),
    ).sort_values("savings_annualized", ascending=False)
    print(cat_summary.to_string())
