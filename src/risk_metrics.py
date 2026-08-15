"""
Stage 2: Core risk metrics (descriptive layer).

Implements the metrics from MacKinlay-adjacent inventory risk theory used in
the original report, as clean, testable, importable functions rather than
notebook cells:

  CSL   - Cycle Service Level
  pL    - Lead Time Variability (coefficient of variation)
  pD    - Demand Variability (coefficient of variation)
  RPN   - Risk Priority Number
  Stockout Risk, Excess Stock Risk, Stock Turnover Ratio (STR)
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


def cycle_service_level(quantity_on_hand: float, lead_time_demand: float) -> float:
    """CSL = Quantity on Hand / Lead Time Demand, capped at 1.0 (can't exceed 100% availability)."""
    if lead_time_demand <= 0:
        return 1.0
    return float(min(quantity_on_hand / lead_time_demand, 1.0))


def demand_variability(daily_demand: pd.Series) -> float:
    """pD = coefficient of variation of daily demand (std / mean)."""
    mean = daily_demand.mean()
    if mean == 0:
        return 0.0
    return float(daily_demand.std(ddof=1) / mean)


def lead_time_variability(lead_time_mean: float, lead_time_std: float) -> float:
    """pL = coefficient of variation of supplier lead time (std / mean)."""
    if lead_time_mean == 0:
        return 0.0
    return float(lead_time_std / lead_time_mean)


def risk_priority_number(csl: float, pL: float, pD: float) -> float:
    """RPN = (1 - CSL) x pL x pD. Higher = more severe inventory risk."""
    return float((1 - csl) * pL * pD)


def stockout_risk(csl: float) -> float:
    return float(1 - csl)


def excess_stock_risk(quantity_on_hand: float, recommended_stock_level: float) -> float:
    return float(max(quantity_on_hand - recommended_stock_level, 0))


def stock_turnover_ratio(total_demand: float, avg_inventory_level: float) -> float:
    if avg_inventory_level <= 0:
        return 0.0
    return float(total_demand / avg_inventory_level)


@dataclass
class SkuRiskProfile:
    sku_id: str
    warehouse_id: str
    csl: float
    pL: float
    pD: float
    rpn: float
    stockout_risk: float
    excess_stock_risk: float
    str_ratio: float


def compute_risk_profile(
    sku_id: str,
    warehouse_id: str,
    daily_sales: pd.Series,
    quantity_on_hand: float,
    lead_time_mean_days: float,
    lead_time_std_days: float,
    recommended_stock_level: float,
) -> SkuRiskProfile:
    """Compute the full risk profile for one SKU-warehouse pair from raw inputs."""
    avg_daily_demand = daily_sales.mean()
    lead_time_demand = avg_daily_demand * lead_time_mean_days

    csl = cycle_service_level(quantity_on_hand, lead_time_demand)
    pD = demand_variability(daily_sales)
    pL = lead_time_variability(lead_time_mean_days, lead_time_std_days)
    rpn = risk_priority_number(csl, pL, pD)
    so_risk = stockout_risk(csl)
    ex_risk = excess_stock_risk(quantity_on_hand, recommended_stock_level)

    total_demand = daily_sales.sum()
    avg_inv = quantity_on_hand if quantity_on_hand > 0 else 1e-6
    str_ratio = stock_turnover_ratio(total_demand, avg_inv)

    return SkuRiskProfile(
        sku_id=sku_id,
        warehouse_id=warehouse_id,
        csl=round(csl, 4),
        pL=round(pL, 4),
        pD=round(pD, 4),
        rpn=round(rpn, 4),
        stockout_risk=round(so_risk, 4),
        excess_stock_risk=round(ex_risk, 2),
        str_ratio=round(str_ratio, 3),
    )


def build_risk_table(conn) -> pd.DataFrame:
    """
    Compute risk metrics for every SKU-warehouse pair present in the database.
    Returns a flat DataFrame ready for the 3D risk matrix / dashboard / downstream stages.
    """
    sales = pd.read_sql("SELECT order_date, warehouse_id, sku_id, units_sold FROM sales", conn)
    inv = pd.read_sql("SELECT * FROM inventory", conn)
    skus = pd.read_sql("SELECT * FROM skus", conn)

    inv = inv.merge(skus, on="sku_id", how="left")

    rows = []
    for _, r in inv.iterrows():
        s = sales[(sales.sku_id == r.sku_id) & (sales.warehouse_id == r.warehouse_id)]["units_sold"]
        if s.empty or s.sum() == 0:
            continue
        profile = compute_risk_profile(
            sku_id=r.sku_id,
            warehouse_id=r.warehouse_id,
            daily_sales=s,
            quantity_on_hand=r.quantity_on_hand,
            lead_time_mean_days=r.lead_time_mean_days,
            lead_time_std_days=r.lead_time_std_days,
            recommended_stock_level=r.reorder_point,
        )
        rows.append(profile.__dict__)

    df = pd.DataFrame(rows)
    df = df.merge(skus[["sku_id", "category", "perishable", "unit_cost", "margin_pct"]], on="sku_id", how="left")
    return df


if __name__ == "__main__":
    from db import get_connection

    conn = get_connection()
    risk_df = build_risk_table(conn)
    out_path = "../outputs/risk_table.csv"
    risk_df.to_csv(out_path, index=False)
    print(f"Computed risk profiles for {len(risk_df):,} SKU-warehouse pairs")
    print(risk_df.sort_values("rpn", ascending=False).head(10)[
        ["sku_id", "warehouse_id", "category", "csl", "pL", "pD", "rpn", "stockout_risk"]
    ].to_string(index=False))
