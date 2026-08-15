import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest

from simulation import simulate_sku_warehouse
from optimization import service_level_safety_stock, cost_minimizing_safety_stock


class TestSimulation:
    def test_zero_policy_means_certain_stockout_for_positive_demand(self):
        rng = np.random.default_rng(0)
        result = simulate_sku_warehouse(
            forecast_mean_daily=20, forecast_std_daily=5,
            lead_time_mean_days=2, lead_time_std_days=0.3,
            current_stock_policy=0, n_sims=2000, rng=rng,
        )
        assert result["p_stockout"] > 0.95

    def test_huge_policy_means_near_zero_stockout(self):
        rng = np.random.default_rng(0)
        result = simulate_sku_warehouse(
            forecast_mean_daily=20, forecast_std_daily=5,
            lead_time_mean_days=2, lead_time_std_days=0.3,
            current_stock_policy=10_000, n_sims=2000, rng=rng,
        )
        assert result["p_stockout"] < 0.01

    def test_probability_bounded(self):
        rng = np.random.default_rng(1)
        result = simulate_sku_warehouse(30, 10, 3, 1, current_stock_policy=90, n_sims=1000, rng=rng)
        assert 0.0 <= result["p_stockout"] <= 1.0

    def test_higher_variance_increases_stockout_probability(self):
        rng1 = np.random.default_rng(5)
        rng2 = np.random.default_rng(5)
        low_var = simulate_sku_warehouse(30, 5, 3, 0.5, current_stock_policy=100, n_sims=3000, rng=rng1)
        high_var = simulate_sku_warehouse(30, 25, 3, 0.5, current_stock_policy=100, n_sims=3000, rng=rng2)
        assert high_var["p_stockout"] >= low_var["p_stockout"]


class TestServiceLevelSafetyStock:
    def test_higher_target_csl_requires_more_safety_stock(self):
        ss_90 = service_level_safety_stock(30, 10, 3, 1, target_csl=0.90)
        ss_99 = service_level_safety_stock(30, 10, 3, 1, target_csl=0.99)
        assert ss_99 > ss_90

    def test_zero_variability_gives_zero_safety_stock(self):
        ss = service_level_safety_stock(30, 0, 3, 0, target_csl=0.95)
        assert ss == pytest.approx(0.0, abs=1e-6)

    def test_nonnegative(self):
        ss = service_level_safety_stock(30, 10, 3, 1, target_csl=0.5)
        assert ss >= 0


class TestCostMinimizingSafetyStock:
    def test_returns_valid_structure(self):
        rng = np.random.default_rng(2)
        result = cost_minimizing_safety_stock(
            forecast_mean_daily=25, forecast_std_daily=8,
            lead_time_mean_days=2, lead_time_std_days=0.5,
            reorder_point_base=50, unit_cost=100, margin_pct=0.2,
            holding_cost_pct_per_year=0.25, current_safety_stock=15,
            n_sims=500, rng=rng,
        )
        assert result["optimal_safety_stock"] >= 0
        assert result["total_cost"] >= 0
        assert 0 <= result["p_stockout_at_optimum"] <= 1

    def test_never_worse_than_status_quo(self):
        """The optimizer must never recommend a policy costing more than
        keeping the current safety stock -- current_safety_stock is always
        injected into the search grid as a no-regret guarantee."""
        rng = np.random.default_rng(3)
        current_ss = 22.0
        result = cost_minimizing_safety_stock(
            forecast_mean_daily=25, forecast_std_daily=8,
            lead_time_mean_days=2, lead_time_std_days=0.5,
            reorder_point_base=50, unit_cost=100, margin_pct=0.2,
            holding_cost_pct_per_year=0.25, current_safety_stock=current_ss,
            n_sims=1500, rng=rng,
        )
        # Evaluate cost AT current_ss under the same conditions/seed family
        from simulation import simulate_sku_warehouse
        rng2 = np.random.default_rng(3)
        sim_at_current = simulate_sku_warehouse(
            25, 8, 2, 0.5, current_stock_policy=50 + current_ss, n_sims=1500, rng=rng2
        )
        holding_cost_per_unit = 100 * 0.25 / 52.0
        cost_at_current = current_ss * holding_cost_per_unit + sim_at_current["expected_stockout_units"] * 100 * 0.2
        # allow small tolerance for Monte Carlo noise between the two independent evaluations
        assert result["total_cost"] <= cost_at_current + 5.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
