"""
Stage 3: Forecasting layer (predictive).

Replaces backward-looking demand variability (historical std/mean) with a
forward-looking forecast + forecast-uncertainty pair per SKU-warehouse, using
Holt-Winters exponential smoothing (statsmodels) as a fast, robust baseline
across 1,500 SKU-warehouse series.

Why Holt-Winters over XGBoost here: with ~181 daily observations per series
and 1,500 series to fit, a per-series classical time-series model is both
faster and more statistically appropriate than a global ML model would be
without substantially more feature engineering (holiday calendars, promos,
etc. not present in this dataset). The architecture supports swapping in
XGBoost per-category later (see `fit_xgboost_category` stub) without changing
downstream consumers.
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")


def forecast_series(daily_sales: pd.Series, horizon_days: int = 14) -> dict:
    """
    Fit exponential smoothing on a single SKU-warehouse daily sales series.
    Returns forecast mean, forecast std (uncertainty), and residual-based CV.
    Falls back to naive mean/std if the series is too short or too sparse
    for Holt-Winters to converge.
    """
    y = daily_sales.reset_index(drop=True).astype(float)
    y = y.clip(lower=0)

    if len(y) < 30 or y.sum() == 0:
        mean = y.mean() if len(y) else 0.0
        std = y.std(ddof=1) if len(y) > 1 else mean * 0.3
        return {
            "forecast_mean_daily": float(mean),
            "forecast_std_daily": float(std),
            "method": "naive_fallback",
        }

    try:
        model = ExponentialSmoothing(
            y, trend=None, seasonal="add", seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        fitted = model.fittedvalues
        residuals = y - fitted
        resid_std = residuals.std(ddof=1)

        fc = model.forecast(horizon_days)
        forecast_mean_daily = float(fc.mean())
        forecast_std_daily = float(max(resid_std, forecast_mean_daily * 0.05))

        return {
            "forecast_mean_daily": max(forecast_mean_daily, 0.0),
            "forecast_std_daily": max(forecast_std_daily, 0.0),
            "method": "holt_winters",
        }
    except Exception:
        mean = y.mean()
        std = y.std(ddof=1) if len(y) > 1 else mean * 0.3
        return {
            "forecast_mean_daily": float(mean),
            "forecast_std_daily": float(std),
            "method": "naive_fallback",
        }


def build_forecast_table(conn, horizon_days: int = 14) -> pd.DataFrame:
    """
    Fit a forecast for every SKU-warehouse series in the database.
    Returns forward-looking demand mean/std/CV to replace historical pD.
    """
    sales = pd.read_sql(
        "SELECT order_date, warehouse_id, sku_id, units_sold FROM sales ORDER BY order_date",
        conn,
    )

    rows = []
    pairs = sales[["sku_id", "warehouse_id"]].drop_duplicates().values
    for sku_id, warehouse_id in pairs:
        s = sales[(sales.sku_id == sku_id) & (sales.warehouse_id == warehouse_id)]["units_sold"]
        if s.sum() == 0:
            continue
        result = forecast_series(s, horizon_days=horizon_days)
        forecast_mean = result["forecast_mean_daily"]
        forecast_std = result["forecast_std_daily"]
        forecast_cv = forecast_std / forecast_mean if forecast_mean > 0 else 0.0
        rows.append({
            "sku_id": sku_id,
            "warehouse_id": warehouse_id,
            "forecast_mean_daily": round(forecast_mean, 3),
            "forecast_std_daily": round(forecast_std, 3),
            "forecast_demand_cv": round(forecast_cv, 4),
            "forecast_method": result["method"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from db import get_connection
    import time

    conn = get_connection()
    t0 = time.time()
    forecast_df = build_forecast_table(conn, horizon_days=14)
    elapsed = time.time() - t0

    out_path = "../outputs/forecast_table.csv"
    forecast_df.to_csv(out_path, index=False)

    print(f"Forecasted {len(forecast_df):,} SKU-warehouse series in {elapsed:.1f}s")
    print(f"Methods used:\n{forecast_df.forecast_method.value_counts().to_string()}")
    print("\nSample forecasts:")
    print(forecast_df.sample(8, random_state=1).to_string(index=False))
