# Q-Commerce Inventory Risk Intelligence System

A risk-based inventory management engine for quick-commerce dark stores — built end to end from raw sales data to a rupee-quantified, cost-optimized reorder policy, with a live interactive dashboard.

**One-line pitch:** *An inventory risk intelligence system for Q-commerce operators — it doesn't just score risk, it simulates it, prices it, and tells you exactly how much safety stock to hold per SKU per warehouse.*

---

## Business Impact (computed on this repo's dataset — 5 dark stores, 300 SKUs)

| Metric | Baseline (as-is) | Optimized | Change |
|---|---|---|---|
| Total inventory cost / replenishment cycle | ₹1,13,579 | ₹53,716 | **-52.7%** |
| Mean stockout probability across fleet | 12.7% | 2.3% | **-10.4 pts** |
| Annualized savings | — | **₹31,12,910** | — |

18 SKU-warehouse pairs were running >20% stockout probability under the baseline policy — completely invisible without simulation, since a static RPN score doesn't tell you *how often* it actually fails.

---

## Architecture

```
Raw sales data (CSV)
        │
        ▼
┌───────────────────┐   Stage 1: ETL + validated SQLite schema
│   db.py            │   (warehouses, skus, sales, inventory — FK-enforced)
└─────────┬──────────┘
          ▼
┌───────────────────┐   Stage 2: Descriptive risk layer
│ risk_metrics.py     │   CSL, Lead-Time Variability (pL), Demand Variability (pD),
└─────────┬──────────┘   Risk Priority Number (RPN), Stockout/Excess Risk, STR
          ▼
┌───────────────────┐   Stage 3: Predictive layer
│ forecasting.py      │   Holt-Winters demand forecast per SKU-warehouse (1,500 series)
└─────────┬──────────┘   → forward-looking demand mean + uncertainty
          ▼
┌───────────────────┐   Stage 4: Simulation layer
│ simulation.py        │   Monte Carlo (2,000+ runs/SKU): P(stockout), expected
└─────────┬──────────┘   stockout units, expected excess units — real distributions,
          │              not point estimates
          ▼
┌───────────────────┐   Stage 5: Optimization layer
│ optimization.py     │   Cost-minimizing safety stock (grid search vs. holding +
└─────────┬──────────┘   stockout cost), with a no-regret-vs-status-quo guarantee
          ▼
┌───────────────────┐   Stage 6: Financial translation
│ financial_impact.py │   Every risk number converted to ₹ (holding cost, lost-margin
└─────────┬──────────┘   stockout cost, net savings, annualized)
          ▼
┌───────────────────┐   Stage 7: Interface
│ dashboard/app.py     │   Streamlit — 3D risk matrix, before/after comparison,
└────────────────────┘   category breakdown, live what-if stress simulator
```

## Dataset

Synthetic-but-parameterized dataset generated in `src/generate_data.py`, structurally mirroring an Instacart-style Q-commerce panel:
- **5 dark stores** (warehouses) across a metro
- **300 SKUs** across 8 categories (Dairy, Fruits & Veg, Bakery, Snacks, Beverages, Personal Care, Home Care, Staples) with category-realistic demand rates, perishability, and lead-time distributions
- **271,500 daily sales transactions** over 6 months, with weekend/festival demand seasonality baked in
- Live network access to Kaggle wasn't available in the build environment, so this generator was used instead — the schema, scale, and demand/lead-time parameter ranges are set to match real Q-commerce operating ranges rather than arbitrary numbers, so every downstream metric is internally consistent and explainable.

## Why each modeling choice was made

- **Holt-Winters over XGBoost for forecasting**: with ~181 daily observations × 1,500 series and no promo/holiday calendar in the data, a per-series classical time-series model is faster and more statistically appropriate than a global ML model would be without substantial extra feature engineering. The forecasting module is structured so a category-level XGBoost model could be swapped in without touching downstream code.
- **Monte Carlo over a closed-form stockout formula**: lead time and demand are both random, and their interaction (demand accumulated over a *random* lead time) doesn't have a clean closed form once both are non-degenerate — simulation handles this directly and gives the full distribution (P50/P95/P99), not just a mean.
- **Grid search with a no-regret constraint over unconstrained optimization**: the cost-minimizing safety-stock search always includes the current policy as a candidate, so the optimizer can never recommend something that performs worse than doing nothing — a standard real-world safeguard, and one that's tested (`test_never_worse_than_status_quo`).

## Repo structure

```
qcommerce-risk-engine/
├── data/                    # generated CSVs (raw data)
├── db/                      # SQLite database (built by src/db.py)
├── src/
│   ├── generate_data.py     # Stage 1a: synthetic dataset generator
│   ├── db.py                 # Stage 1b: schema + ETL + validation
│   ├── risk_metrics.py       # Stage 2: CSL / pL / pD / RPN
│   ├── forecasting.py        # Stage 3: Holt-Winters demand forecast
│   ├── simulation.py         # Stage 4: Monte Carlo stockout simulation
│   ├── optimization.py       # Stage 5: cost-minimizing safety stock
│   └── financial_impact.py   # Stage 6: ₹ business impact translation
├── dashboard/
│   └── app.py                 # Stage 7: Streamlit interactive dashboard
├── tests/
│   ├── test_risk_metrics.py             # 19 unit tests
│   └── test_simulation_optimization.py  # 9 unit tests
├── outputs/                  # generated result tables (CSV)
├── run_pipeline.py           # one-command full pipeline runner
└── requirements.txt
```

## Setup & reproduction

```bash
pip install -r requirements.txt

# Run the full pipeline (data gen → DB → risk metrics → forecast →
# simulation → optimization → financial impact), ~70s end to end:
python run_pipeline.py

# Run the test suite (28 tests):
pytest tests/ -v

# Launch the interactive dashboard:
streamlit run dashboard/app.py
```

## Methodology reference

Built on the risk-based inventory framework (CSL, Lead Time Variability, Demand Variability, RPN) with the following formulas:

```
CSL = Quantity on Hand / Lead Time Demand
pL  = Lead Time Std / Lead Time Mean
pD  = Demand Std / Demand Mean
RPN = (1 - CSL) × pL × pD

Safety Stock (service-level target) = z × √(LT·σ_D² + D̄²·σ_LT²)
Total cost(SS) = Holding Cost(SS) + Expected Stockout Cost(SS)
```

## What this project demonstrates

- End-to-end data engineering: ETL, schema validation, foreign-key integrity checks
- Statistical forecasting at scale (1,500 independent time series)
- Monte Carlo simulation for risk quantification under joint demand/lead-time uncertainty
- Constrained optimization with a real-world safety guarantee (no-regret vs. status quo)
- Translating technical risk metrics into a rupee-denominated business case
- Test-driven development (28 unit tests across the risk/simulation/optimization modules)
- An interactive, deployable analytics interface (not just static charts)
