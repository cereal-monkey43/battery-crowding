"""Tests for the battery dispatch simulator."""
import numpy as np
import pytest

from app.backtest.battery import BatteryParams, BatterySimulator


@pytest.fixture
def sim():
    return BatterySimulator(BatteryParams())


class TestBatterySimulator:
    def test_initial_soc(self, sim):
        assert abs(sim.state.soc - 0.5) < 1e-9

    def test_charge_increases_soc(self, sim):
        soc_before = sim.state.soc
        result = sim.charge(idx=0, rt_lmp=10.0, day_of_year=1)
        assert sim.state.soc > soc_before
        assert result.action == "charge"

    def test_discharge_decreases_soc(self, sim):
        soc_before = sim.state.soc
        result = sim.discharge(idx=0, rt_lmp=100.0, day_of_year=1)
        assert sim.state.soc < soc_before
        assert result.action == "discharge"

    def test_soc_bounded(self, sim):
        # Repeatedly charge to hit max_soc
        for i in range(100):
            sim.charge(idx=i, rt_lmp=5.0, day_of_year=1)
        assert sim.state.soc <= sim.params.max_soc + 1e-9

    def test_soc_min_bounded(self, sim):
        # Set SOC to minimum, discharge should be blocked
        sim.state.soc = sim.params.min_soc
        result = sim.discharge(idx=0, rt_lmp=100.0, day_of_year=1)
        assert result.action in ("idle", "discharge")  # may fire with tiny amount
        assert sim.state.soc >= sim.params.min_soc - 1e-9

    def test_revenue_positive_on_discharge(self, sim):
        result = sim.discharge(idx=0, rt_lmp=100.0, day_of_year=1)
        if result.action == "discharge":
            assert result.revenue > 0

    def test_cost_incurred_on_charge(self, sim):
        result = sim.charge(idx=0, rt_lmp=10.0, day_of_year=1)
        if result.action == "charge":
            assert result.revenue <= 0  # cost of charging

    def test_degradation_cost_applied(self, sim):
        result = sim.discharge(idx=0, rt_lmp=100.0, day_of_year=1)
        if result.action == "discharge":
            assert result.degradation_cost > 0

    def test_results_to_df(self, sim):
        for i in range(10):
            sim.charge(idx=i, rt_lmp=5.0, day_of_year=1)
            sim.discharge(idx=i, rt_lmp=80.0, day_of_year=1)
        df = sim.results_to_df()
        assert not df.is_empty()
        assert "net_pnl" in df.columns
        assert "soc_after" in df.columns

    def test_cycle_limit_enforced(self, sim):
        p = sim.params
        max_mwh = p.max_cycles_per_day * p.energy_mwh

        for i in range(1000):
            sim.charge(idx=i, rt_lmp=5.0, day_of_year=1)

        assert sim.state.daily_mwh_cycled <= max_mwh + 1e-6

    def test_round_trip_efficiency(self, sim):
        sim.reset()
        # Charge 10 MWh electrical
        result = sim.charge(idx=0, rt_lmp=0.0, day_of_year=1, size_fraction=1.0)
        charge_mwh = result.mwh
        # With charge efficiency, energy stored = charge_mwh * sqrt(0.86)
        expected_soc_increase = charge_mwh * sim.params.charge_efficiency / sim.params.energy_mwh
        actual_soc_increase = result.soc_after - result.soc_before
        assert abs(actual_soc_increase - expected_soc_increase) < 1e-6


class TestBatteryParams:
    def test_round_trip_product(self):
        p = BatteryParams(round_trip_efficiency=0.86)
        assert abs(p.charge_efficiency * p.discharge_efficiency - 0.86) < 1e-6

    def test_interval_hours(self):
        p = BatteryParams(dispatch_interval_minutes=5)
        assert abs(p.interval_hours - 5 / 60) < 1e-9
