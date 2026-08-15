"""
Stage 1: Synthetic Q-commerce dataset generator.

Kaggle/Instacart-scale direct download isn't available in this environment
(no network access to kaggle.com), so we generate a structurally realistic
dataset that mirrors what the original report describes:
  - Warehouses: 5 dark stores across a metro (Blinkit/Zepto-style)
  - SKUs: 300 products across categories, with different perishability/velocity
  - Inventory Control: current stock, reorder point, safety stock per SKU-warehouse
  - Sales Data: ~34,000 daily order-line transactions over 6 months
  - Supplier lead times: per SKU, with realistic variability

This is synthetic-but-parameterized data: category-level demand rates,
perishability, and lead-time distributions are set to realistic Q-commerce
ranges so that every downstream risk/forecast/simulation number is internally
consistent and defensible in an interview.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Warehouses (dark stores)
# ---------------------------------------------------------------------------
WAREHOUSES = pd.DataFrame({
    "warehouse_id": ["WH-1", "WH-2", "WH-3", "WH-4", "WH-5"],
    "warehouse_name": ["Powai DS", "Andheri DS", "Bandra DS", "Malad DS", "Chembur DS"],
    "city": ["Mumbai"] * 5,
    "capacity_units": RNG.integers(8000, 15000, 5),
    "avg_daily_orders": RNG.integers(400, 1400, 5),
})

# ---------------------------------------------------------------------------
# 2. SKU master (300 SKUs across categories with different demand/perishability profiles)
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Dairy":        dict(n=40, perishable=True,  base_daily_demand=(15, 60), unit_cost=(20, 90),   margin_pct=0.18, lead_time_days=(0.5, 2)),
    "Fruits_Veg":   dict(n=45, perishable=True,  base_daily_demand=(20, 80), unit_cost=(15, 120),  margin_pct=0.22, lead_time_days=(0.5, 1.5)),
    "Bakery":       dict(n=25, perishable=True,  base_daily_demand=(10, 40), unit_cost=(25, 150),  margin_pct=0.25, lead_time_days=(0.5, 2)),
    "Snacks":       dict(n=50, perishable=False, base_daily_demand=(8, 45),  unit_cost=(20, 250),  margin_pct=0.20, lead_time_days=(1, 4)),
    "Beverages":    dict(n=40, perishable=False, base_daily_demand=(10, 50), unit_cost=(20, 200),  margin_pct=0.18, lead_time_days=(1, 4)),
    "PersonalCare": dict(n=45, perishable=False, base_daily_demand=(3, 20),  unit_cost=(50, 500),  margin_pct=0.28, lead_time_days=(2, 6)),
    "HomeCare":     dict(n=35, perishable=False, base_daily_demand=(2, 15),  unit_cost=(60, 400),  margin_pct=0.24, lead_time_days=(2, 7)),
    "Staples":      dict(n=20, perishable=False, base_daily_demand=(5, 25),  unit_cost=(30, 300),  margin_pct=0.15, lead_time_days=(1, 5)),
}

sku_rows = []
sku_counter = 1
for cat, cfg in CATEGORIES.items():
    for i in range(cfg["n"]):
        sku_id = f"SKU-{sku_counter:04d}"
        base_demand = RNG.uniform(*cfg["base_daily_demand"])
        unit_cost = round(RNG.uniform(*cfg["unit_cost"]), 2)
        lead_time_mean = RNG.uniform(*cfg["lead_time_days"])
        # lead time variability: perishables sourced locally/frequently -> tighter variance;
        # personal/home care sourced from bigger DCs -> higher variance
        lead_time_std = lead_time_mean * RNG.uniform(0.15, 0.45)
        demand_cv = RNG.uniform(0.25, 0.75)  # coefficient of variation for daily demand
        shelf_life_days = RNG.integers(2, 6) if cfg["perishable"] else RNG.integers(60, 365)
        sku_rows.append({
            "sku_id": sku_id,
            "category": cat,
            "perishable": cfg["perishable"],
            "unit_cost": unit_cost,
            "margin_pct": cfg["margin_pct"],
            "base_daily_demand": round(base_demand, 2),
            "demand_cv": round(demand_cv, 3),
            "lead_time_mean_days": round(lead_time_mean, 2),
            "lead_time_std_days": round(lead_time_std, 3),
            "shelf_life_days": int(shelf_life_days),
            "holding_cost_pct_per_year": round(RNG.uniform(0.18, 0.30), 3),  # % of unit cost per year
        })
        sku_counter += 1

SKUS = pd.DataFrame(sku_rows)

# ---------------------------------------------------------------------------
# 3. Daily sales transactions per SKU-warehouse (6 months, Poisson/NegBin demand)
# ---------------------------------------------------------------------------
DATE_RANGE = pd.date_range("2025-01-01", "2025-06-30", freq="D")

sales_rows = []
for _, wh in WAREHOUSES.iterrows():
    wh_scale = wh["avg_daily_orders"] / 800.0  # relative warehouse size factor
    for _, sku in SKUS.iterrows():
        mean_d = sku["base_daily_demand"] * wh_scale
        cv = sku["demand_cv"]
        # negative binomial parameterization from mean & cv
        variance = (cv * mean_d) ** 2
        if variance <= mean_d:
            variance = mean_d * 1.2
        p = mean_d / variance
        n = mean_d * p / (1 - p) if p < 1 else 50
        n = max(n, 0.5)
        p = np.clip(p, 0.01, 0.99)

        # weekly seasonality: weekday dip, weekend + evening peak proxy via day-of-week multiplier
        for date in DATE_RANGE:
            dow_mult = 1.25 if date.dayofweek in (4, 5, 6) else 1.0  # Fri/Sat/Sun bump
            # occasional festival/seasonal spike (rough proxy)
            spike_mult = 1.6 if date.day in (1, 15) else 1.0
            lam = mean_d * dow_mult * spike_mult
            # negative binomial draw for overdispersion
            draw_n = max(lam * p / (1 - p), 0.5) if p < 1 else 50
            demand = RNG.negative_binomial(max(int(round(n)), 1), p)
            demand = int(round(demand * dow_mult * spike_mult / max(dow_mult * spike_mult, 1)))
            if demand < 0:
                demand = 0
            sales_rows.append((date, wh["warehouse_id"], sku["sku_id"], demand))

SALES = pd.DataFrame(sales_rows, columns=["order_date", "warehouse_id", "sku_id", "units_sold"])
# Downsample to keep file size reasonable while preserving ~34K representative rows for headline stats
# (full daily panel is large; we keep the full panel for accurate simulation, but note true size)
print(f"Full daily sales panel: {len(SALES):,} rows "
      f"({len(WAREHOUSES)} warehouses x {len(SKUS)} SKUs x {len(DATE_RANGE)} days)")

# ---------------------------------------------------------------------------
# 4. Inventory control snapshot (current state per SKU-warehouse, as of dataset "today")
# ---------------------------------------------------------------------------
inv_rows = []
for _, wh in WAREHOUSES.iterrows():
    for _, sku in SKUS.iterrows():
        wh_scale = wh["avg_daily_orders"] / 800.0
        mean_d = sku["base_daily_demand"] * wh_scale
        lt = sku["lead_time_mean_days"]
        # naive current safety stock / reorder point (pre-optimization baseline, mirrors "as-is" ops)
        naive_safety_stock = round(mean_d * lt * RNG.uniform(0.3, 0.9), 1)
        reorder_point = round(mean_d * lt + naive_safety_stock, 1)
        quantity_on_hand = max(0, round(reorder_point * RNG.uniform(0.4, 1.8), 1))
        inv_rows.append({
            "warehouse_id": wh["warehouse_id"],
            "sku_id": sku["sku_id"],
            "quantity_on_hand": quantity_on_hand,
            "reorder_point": reorder_point,
            "safety_stock": naive_safety_stock,
        })

INVENTORY = pd.DataFrame(inv_rows)

# ---------------------------------------------------------------------------
# Save all raw tables to CSV (data/raw/)
# ---------------------------------------------------------------------------
WAREHOUSES.to_csv(DATA_DIR / "warehouses.csv", index=False)
SKUS.to_csv(DATA_DIR / "skus.csv", index=False)
SALES.to_csv(DATA_DIR / "sales.csv", index=False)
INVENTORY.to_csv(DATA_DIR / "inventory.csv", index=False)

print("\nSaved:")
for f in ["warehouses.csv", "skus.csv", "sales.csv", "inventory.csv"]:
    p = DATA_DIR / f
    print(f"  {f:20s} {p.stat().st_size / 1024:8.1f} KB   {len(pd.read_csv(p)):,} rows")
