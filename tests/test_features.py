"""Tests for the feature engineering pipeline."""
import numpy as np
import polars as pl
import pytest

from app.features import (
    lmp_features,
    spread_features,
    congestion_features,
    ramp_features,
    renewable_features,
    battery_pressure_features,
    flexibility_features,
    executability_features,
    regime_features,
)


def _make_lmp_df(n: int = 300, freq_min: int = 5) -> pl.DataFrame:
    import pandas as pd
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{freq_min}min", tz="UTC")
    rng = np.random.default_rng(42)
    return pl.DataFrame({
        "timestamp_utc": ts.to_pydatetime().tolist(),
        "lmp": rng.normal(50, 20, n).tolist(),
        "congestion": rng.normal(0, 5, n).tolist(),
        "energy": rng.normal(45, 15, n).tolist(),
        "losses": rng.normal(2, 1, n).tolist(),
    })


def _make_system_df(n: int = 300) -> pl.DataFrame:
    import pandas as pd
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(42)
    return pl.DataFrame({
        "timestamp_utc": ts.to_pydatetime().tolist(),
        "actual_load_mw": rng.normal(25000, 3000, n).tolist(),
        "solar_mw": np.abs(rng.normal(5000, 2000, n)).tolist(),
        "wind_mw": np.abs(rng.normal(2000, 1000, n)).tolist(),
    })


class TestLMPFeatures:
    def test_basic_output(self):
        rt_df = _make_lmp_df()
        result = lmp_features.compute(rt_df, pl.DataFrame(), freq_min=5)
        assert "rt_lmp" in result.columns
        assert "price_spike" in result.columns
        assert "negative_price" in result.columns
        assert "spike_frequency_7d" in result.columns
        assert len(result) == len(rt_df)

    def test_negative_price_flag(self):
        import pandas as pd
        ts = pd.date_range("2024-01-01", periods=100, freq="5min", tz="UTC")
        df = pl.DataFrame({
            "timestamp_utc": ts.to_pydatetime().tolist(),
            "lmp": [-10.0] * 50 + [50.0] * 50,
            "congestion": [0.0] * 100,
            "energy": [45.0] * 100,
            "losses": [2.0] * 100,
        })
        result = lmp_features.compute(df, pl.DataFrame(), freq_min=5)
        neg_flags = result["negative_price"].to_list()
        assert all(f == 1.0 for f in neg_flags[:50])
        assert all(f == 0.0 for f in neg_flags[50:])


class TestSpreadFeatures:
    def test_spread_computed(self):
        rt_df = _make_lmp_df()
        df = lmp_features.compute(rt_df, pl.DataFrame(), freq_min=5)
        result = spread_features.compute(df, freq_min=5)
        assert "da_rt_spread" in result.columns
        assert "abs_spread" in result.columns
        assert "spread_visibility" in result.columns

    def test_spread_equals_rt_minus_da(self):
        import pandas as pd
        n = 200
        ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
        df = pl.DataFrame({
            "timestamp_utc": ts.to_pydatetime().tolist(),
            "rt_lmp": [60.0] * n,
            "da_lmp": [50.0] * n,
            "congestion_component": [0.0] * n,
            "hour_of_day": [12] * n,
            "day_of_week": [1] * n,
            "price_spike": [0.0] * n,
            "negative_price": [0.0] * n,
            "spike_frequency_7d": [0.0] * n,
            "negative_price_frequency_7d": [0.0] * n,
            "price_volatility_24h": [5.0] * n,
            "rt_lmp_q20_7d": [40.0] * n,
            "rt_lmp_q80_7d": [70.0] * n,
        })
        result = spread_features.compute(df, freq_min=5)
        spreads = result["da_rt_spread"].drop_nulls().to_list()
        assert all(abs(s - 10.0) < 1e-6 for s in spreads)


class TestBatteryPressureFeatures:
    def test_pressure_in_range(self):
        rt_df = _make_lmp_df()
        sys_df = _make_system_df()
        df = lmp_features.compute(rt_df, pl.DataFrame(), freq_min=5)
        df = spread_features.compute(df, freq_min=5)
        df = congestion_features.compute(df, freq_min=5)
        df = df.join(sys_df.drop("timestamp_utc").with_columns(
            pl.lit(None).alias("_drop")
        )[:0], how="cross")
        df = df.with_columns([
            pl.lit(0.0).alias("solar_mw"),
            pl.lit(0.0).alias("wind_mw"),
            pl.lit(0.0).alias("actual_load_mw"),
        ])
        result = battery_pressure_features.compute(df, freq_min=5)
        assert "battery_charge_pressure" in result.columns
        assert "battery_discharge_pressure" in result.columns
        charge_vals = result["battery_charge_pressure"].drop_nulls().to_numpy()
        assert (charge_vals >= 0).all() and (charge_vals <= 1).all()


class TestRegimeClassifier:
    def test_all_regimes_valid(self):
        import pandas as pd
        n = 500
        ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
        rng = np.random.default_rng(42)
        df = pl.DataFrame({
            "timestamp_utc": ts.to_pydatetime().tolist(),
            "opportunity_score": rng.normal(0, 1.5, n).tolist(),
            "flexibility_exhaustion_score": rng.normal(0, 1.5, n).tolist(),
            "battery_charge_pressure": np.abs(rng.normal(0.5, 0.3, n)).tolist(),
            "battery_discharge_pressure": np.abs(rng.normal(0.5, 0.3, n)).tolist(),
            "renewable_oversupply_score": rng.normal(0, 1.5, n).tolist(),
            "net_load_ramp_1h": np.abs(rng.normal(500, 300, n)).tolist(),
            "executable_flexibility_score": rng.normal(0, 1, n).tolist(),
            "executability_score": rng.normal(0, 1, n).tolist(),
            "convexity_score": rng.normal(0, 1.5, n).tolist(),
            "congestion_z_24h": rng.normal(0, 1.5, n).tolist(),
        })
        result = regime_features.classify(df)
        assert "regime" in result.columns
        regimes = result["regime"].to_numpy()
        assert set(np.unique(regimes)).issubset({0, 1, 2, 3, 4, 5, 6})

    def test_exhaustion_regime_fires(self):
        import pandas as pd
        df = pl.DataFrame({
            "timestamp_utc": [pd.Timestamp("2024-01-01", tz="UTC")],
            "opportunity_score": [0.5],
            "flexibility_exhaustion_score": [3.0],  # Very high
            "battery_charge_pressure": [0.5],
            "battery_discharge_pressure": [0.5],
            "renewable_oversupply_score": [0.0],
            "net_load_ramp_1h": [100.0],
            "executable_flexibility_score": [-1.0],  # <= 0
            "executability_score": [0.0],
            "convexity_score": [0.0],
            "congestion_z_24h": [0.0],
        })
        result = regime_features.classify(df)
        assert result["regime"][0] == 4  # Flexibility Exhaustion
