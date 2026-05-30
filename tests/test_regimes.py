"""Tests for regime classification."""
import numpy as np
import polars as pl
import pytest

from app.features.regime_features import classify, REGIME_NAMES


def _base_row(**overrides):
    import pandas as pd
    base = {
        "timestamp_utc": [pd.Timestamp("2024-01-01", tz="UTC")],
        "opportunity_score": [0.0],
        "flexibility_exhaustion_score": [0.0],
        "battery_charge_pressure": [0.5],
        "battery_discharge_pressure": [0.5],
        "renewable_oversupply_score": [0.0],
        "net_load_ramp_1h": [100.0],
        "executable_flexibility_score": [0.5],
        "executability_score": [0.0],
        "convexity_score": [0.0],
        "congestion_z_24h": [0.0],
    }
    for k, v in overrides.items():
        base[k] = [v]
    return pl.DataFrame(base)


class TestRegimeClassifier:
    def test_normal_regime(self):
        df = _base_row(opportunity_score=0.5, flexibility_exhaustion_score=0.5)
        result = classify(df)
        assert result["regime"][0] == 0

    def test_opportunity_emerging(self):
        df = _base_row(opportunity_score=2.0, flexibility_exhaustion_score=0.5, executability_score=1.0)
        result = classify(df)
        assert result["regime"][0] == 1

    def test_flexibility_exhaustion(self):
        df = _base_row(
            flexibility_exhaustion_score=3.0,
            executable_flexibility_score=-1.0,
        )
        result = classify(df)
        assert result["regime"][0] == 4

    def test_decayed_arbitrage(self):
        df = _base_row(opportunity_score=2.0, executability_score=-1.0)
        result = classify(df)
        assert result["regime"][0] == 5

    def test_convex_congestion(self):
        df = _base_row(convexity_score=3.0, congestion_z_24h=2.5)
        result = classify(df)
        assert result["regime"][0] == 6

    def test_synchronized_charging(self):
        df = _base_row(
            battery_charge_pressure=2.0,
            renewable_oversupply_score=2.0,
            flexibility_exhaustion_score=0.5,
        )
        result = classify(df)
        assert result["regime"][0] == 2

    def test_all_regime_names_defined(self):
        assert len(REGIME_NAMES) == 7
        for i in range(7):
            assert i in REGIME_NAMES
