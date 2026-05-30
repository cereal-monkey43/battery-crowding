"""Tests for backtest metrics computation."""
import numpy as np
import polars as pl
import pytest

from app.backtest.metrics import compute_metrics, compare_strategies
from app.backtest.battery import BatterySimulator, BatteryParams
from app.backtest.strategies import strategy_a_naive, strategy_c_flextrap


def _make_backtest_df(n: int = 200) -> pl.DataFrame:
    import pandas as pd
    rng = np.random.default_rng(42)
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    actions = np.random.choice(["charge", "discharge", "idle"], size=n, p=[0.3, 0.3, 0.4])
    pnl = np.where(actions == "discharge", rng.normal(50, 30, n),
                   np.where(actions == "charge", rng.normal(-30, 15, n), 0.0))
    return pl.DataFrame({
        "timestamp_utc": ts.to_pydatetime().tolist(),
        "action": actions.tolist(),
        "net_pnl": pnl.tolist(),
        "revenue": (pnl * 1.2).tolist(),
        "degradation_cost": np.abs(rng.normal(2, 0.5, n)).tolist(),
        "transaction_cost": np.abs(rng.normal(0.5, 0.1, n)).tolist(),
        "mwh": np.where(actions != "idle", rng.normal(0.5, 0.1, n), 0.0).tolist(),
        "rt_lmp": rng.normal(50, 20, n).tolist(),
        "regime": np.random.choice([0, 1, 2, 3, 4, 5], size=n).tolist(),
        "strategy": ["A"] * n,
        "node_id": ["TEST_NODE"] * n,
        "soc_before": np.clip(rng.normal(0.5, 0.1, n), 0.1, 0.9).tolist(),
        "soc_after": np.clip(rng.normal(0.5, 0.1, n), 0.1, 0.9).tolist(),
    })


class TestComputeMetrics:
    def test_basic_metrics_present(self):
        df = _make_backtest_df()
        m = compute_metrics(df)
        assert "net_revenue" in m
        assert "hit_rate" in m
        assert "max_drawdown" in m
        assert "false_positive_rate" in m
        assert "avg_capture_ratio" in m

    def test_hit_rate_in_range(self):
        df = _make_backtest_df()
        m = compute_metrics(df)
        assert 0.0 <= m["hit_rate"] <= 1.0

    def test_max_drawdown_nonnegative(self):
        df = _make_backtest_df()
        m = compute_metrics(df)
        assert m["max_drawdown"] >= 0.0

    def test_empty_df_returns_empty(self):
        m = compute_metrics(pl.DataFrame())
        assert m == {}

    def test_by_regime_present(self):
        df = _make_backtest_df()
        m = compute_metrics(df)
        assert "by_regime" in m
        assert isinstance(m["by_regime"], dict)


class TestStrategies:
    def test_strategy_a_charges_low_price(self):
        row = {"rt_lmp": 5.0, "rt_lmp_q20_7d": 20.0, "rt_lmp_q80_7d": 80.0}
        result = strategy_a_naive(row)
        assert result.action == "charge"

    def test_strategy_a_discharges_high_price(self):
        row = {"rt_lmp": 150.0, "rt_lmp_q20_7d": 20.0, "rt_lmp_q80_7d": 80.0}
        result = strategy_a_naive(row)
        assert result.action == "discharge"

    def test_strategy_a_idle_mid_price(self):
        row = {"rt_lmp": 50.0, "rt_lmp_q20_7d": 20.0, "rt_lmp_q80_7d": 80.0}
        result = strategy_a_naive(row)
        assert result.action == "idle"

    def test_strategy_c_blocks_exhaustion(self):
        row = {
            "opportunity_score": 2.0,
            "flexibility_exhaustion_score": 3.0,
            "executable_flexibility_score": 0.5,
            "regime": 0,
            "battery_synchronization_pressure": 0.5,
            "da_rt_spread": 15.0,
        }
        result = strategy_c_flextrap(row)
        assert result.action == "idle"
        assert "exhaustion" in result.reason

    def test_strategy_c_blocks_low_exec_flex(self):
        row = {
            "opportunity_score": 2.0,
            "flexibility_exhaustion_score": 0.5,
            "executable_flexibility_score": -0.5,
            "regime": 0,
            "battery_synchronization_pressure": 0.5,
            "da_rt_spread": 15.0,
        }
        result = strategy_c_flextrap(row)
        assert result.action == "idle"

    def test_strategy_c_dispatches_when_favorable(self):
        row = {
            "opportunity_score": 2.0,
            "flexibility_exhaustion_score": 0.5,
            "executable_flexibility_score": 1.0,
            "regime": 0,
            "battery_synchronization_pressure": 0.5,
            "da_rt_spread": 15.0,
        }
        result = strategy_c_flextrap(row)
        assert result.action == "discharge"
        assert result.size_fraction == 1.0
