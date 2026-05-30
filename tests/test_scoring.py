"""Tests for scoring and executability metrics."""
import numpy as np
import polars as pl
import pytest


def _make_feature_df(n: int = 200) -> pl.DataFrame:
    import pandas as pd
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(42)
    return pl.DataFrame({
        "timestamp_utc": ts.to_pydatetime().tolist(),
        "node_id": ["TEST_NODE"] * n,
        "rt_lmp": rng.normal(50, 20, n).tolist(),
        "da_lmp": rng.normal(48, 18, n).tolist(),
        "da_rt_spread": rng.normal(2, 10, n).tolist(),
        "abs_spread": np.abs(rng.normal(2, 10, n)).tolist(),
        "spread_visibility": rng.normal(0, 1, n).tolist(),
        "congestion_component": rng.normal(0, 5, n).tolist(),
        "congestion_z_24h": rng.normal(0, 1, n).tolist(),
        "congestion_persistence_24h": np.abs(rng.normal(0.2, 0.1, n)).tolist(),
        "congestion_tail_ratio_7d": np.abs(rng.normal(2, 0.5, n)).tolist(),
        "price_volatility_24h": np.abs(rng.normal(5, 2, n)).tolist(),
        "spike_frequency_7d": np.abs(rng.normal(0.05, 0.03, n)).tolist(),
        "negative_price_frequency_7d": np.abs(rng.normal(0.02, 0.01, n)).tolist(),
        "net_load_ramp_1h": np.abs(rng.normal(500, 300, n)).tolist(),
        "renewable_oversupply_score": rng.normal(0, 1, n).tolist(),
        "battery_synchronization_pressure": np.abs(rng.normal(0.8, 0.3, n)).tolist(),
        "battery_charge_pressure": np.abs(rng.normal(0.5, 0.2, n)).tolist(),
        "battery_discharge_pressure": np.abs(rng.normal(0.5, 0.2, n)).tolist(),
        "recharge_scarcity_score": rng.normal(0, 1, n).tolist(),
        "executable_flexibility_score": rng.normal(0, 1, n).tolist(),
        "flexibility_exhaustion_score": rng.normal(0, 1, n).tolist(),
        "price_spike": (rng.uniform(0, 1, n) > 0.95).astype(float).tolist(),
        "negative_price": (rng.uniform(0, 1, n) > 0.95).astype(float).tolist(),
        "hour_of_day": (np.arange(n) % 24).tolist(),
        "day_of_week": (np.arange(n) % 7).tolist(),
    })


class TestExecutabilityFeatures:
    def test_opportunity_score_computed(self):
        from app.features.executability_features import compute
        df = _make_feature_df()
        result = compute(df)
        assert "opportunity_score" in result.columns
        assert "executability_score" in result.columns
        assert "convexity_score" in result.columns
        assert len(result) == len(df)

    def test_scores_finite(self):
        from app.features.executability_features import compute
        df = _make_feature_df()
        result = compute(df)
        for col in ["opportunity_score", "executability_score", "convexity_score"]:
            vals = result[col].drop_nulls().to_numpy()
            assert np.all(np.isfinite(vals)), f"{col} has non-finite values"

    def test_opportunity_score_positive_with_high_spread(self):
        from app.features.executability_features import compute
        import pandas as pd
        n = 300
        ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
        df = _make_feature_df(n)
        # Force high abs_spread
        df = df.with_columns(pl.lit(50.0).alias("abs_spread"))
        result = compute(df)
        opp = result["opportunity_score"].drop_nulls().to_numpy()
        # Mean should be positive with high spreads
        assert np.mean(opp) > 0
