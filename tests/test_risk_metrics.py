import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest

from risk_metrics import (
    cycle_service_level,
    demand_variability,
    lead_time_variability,
    risk_priority_number,
    stockout_risk,
    excess_stock_risk,
    stock_turnover_ratio,
    compute_risk_profile,
)


class TestCycleServiceLevel:
    def test_normal_case(self):
        assert cycle_service_level(100, 50) == 1.0  # capped at 1.0

    def test_partial_availability(self):
        assert cycle_service_level(30, 60) == pytest.approx(0.5)

    def test_zero_lead_time_demand(self):
        assert cycle_service_level(10, 0) == 1.0

    def test_zero_stock(self):
        assert cycle_service_level(0, 50) == 0.0


class TestDemandVariability:
    def test_constant_demand_is_zero_variability(self):
        s = pd.Series([10, 10, 10, 10])
        assert demand_variability(s) == pytest.approx(0.0)

    def test_zero_mean_returns_zero(self):
        s = pd.Series([0, 0, 0])
        assert demand_variability(s) == 0.0

    def test_known_cv(self):
        s = pd.Series([10, 20, 30, 40, 50])
        expected_cv = s.std(ddof=1) / s.mean()
        assert demand_variability(s) == pytest.approx(expected_cv)


class TestLeadTimeVariability:
    def test_zero_mean(self):
        assert lead_time_variability(0, 5) == 0.0

    def test_normal(self):
        assert lead_time_variability(10, 2) == pytest.approx(0.2)


class TestRPN:
    def test_perfect_service_zero_risk(self):
        assert risk_priority_number(1.0, 0.5, 0.5) == 0.0

    def test_worst_case(self):
        assert risk_priority_number(0.0, 1.0, 1.0) == 1.0

    def test_monotonic_in_csl(self):
        low_csl_rpn = risk_priority_number(0.3, 0.4, 0.4)
        high_csl_rpn = risk_priority_number(0.9, 0.4, 0.4)
        assert low_csl_rpn > high_csl_rpn


class TestStockoutAndExcessRisk:
    def test_stockout_risk_complement_of_csl(self):
        assert stockout_risk(0.8) == pytest.approx(0.2)

    def test_excess_stock_risk_floor_at_zero(self):
        assert excess_stock_risk(10, 50) == 0.0  # understocked, not excess

    def test_excess_stock_risk_positive(self):
        assert excess_stock_risk(80, 50) == 30.0


class TestSTR:
    def test_zero_inventory_returns_zero(self):
        assert stock_turnover_ratio(100, 0) == 0.0

    def test_normal_ratio(self):
        assert stock_turnover_ratio(300, 100) == pytest.approx(3.0)


class TestComputeRiskProfile:
    def test_integration_shapes_are_sane(self):
        daily_sales = pd.Series(np.random.default_rng(0).poisson(20, 90))
        profile = compute_risk_profile(
            sku_id="SKU-TEST",
            warehouse_id="WH-TEST",
            daily_sales=daily_sales,
            quantity_on_hand=150,
            lead_time_mean_days=2.0,
            lead_time_std_days=0.5,
            recommended_stock_level=120,
        )
        assert 0.0 <= profile.csl <= 1.0
        assert 0.0 <= profile.rpn <= 1.0
        assert profile.pL == pytest.approx(0.25)
        assert profile.excess_stock_risk >= 0

    def test_high_variability_sku_flagged_higher_risk_than_stable_sku(self):
        stable = pd.Series([20] * 90)
        volatile = pd.Series(np.random.default_rng(1).choice([0, 5, 60, 80], size=90))

        stable_profile = compute_risk_profile(
            "S1", "WH-1", stable, quantity_on_hand=40,
            lead_time_mean_days=2.0, lead_time_std_days=0.3, recommended_stock_level=50,
        )
        volatile_profile = compute_risk_profile(
            "S2", "WH-1", volatile, quantity_on_hand=40,
            lead_time_mean_days=2.0, lead_time_std_days=0.3, recommended_stock_level=50,
        )
        assert volatile_profile.pD > stable_profile.pD


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
