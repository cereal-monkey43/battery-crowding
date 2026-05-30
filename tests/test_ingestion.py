"""Tests for ingestion normalization functions (no live API calls)."""
import pandas as pd
import polars as pl
import pytest

from app.ingestion.caiso_lmp import _normalize_lmp, _normalize_oasis_lmp
from app.ingestion.caiso_fuelmix import _normalize_fuelmix_gs


class TestLMPNormalization:
    def test_oasis_lmp_normalization(self):
        df = pd.DataFrame({
            "INTERVALSTARTTIME_GMT": ["2024-01-01T00:00:00+0000"],
            "NODE": ["TH_NP15_GEN-APND"],
            "MW": [55.0],
            "LMP_TYPE": ["LMP"],
        })
        result = _normalize_oasis_lmp(df, "DAM")
        assert "timestamp_utc" in result.columns
        assert "node_id" in result.columns
        assert "market" in result.columns
        assert result["market"][0] == "DAM"

    def test_gridstatus_lmp_normalization(self):
        df = pd.DataFrame({
            "interval_start_utc": [pd.Timestamp("2024-01-01", tz="UTC")],
            "location": ["TH_NP15_GEN-APND"],
            "lmp": [55.0],
            "energy": [50.0],
            "congestion": [3.0],
            "loss": [2.0],    # GridStatus uses 'loss' not 'losses'
        })
        result = _normalize_lmp(df, market="RTM", source="gridstatus")
        assert "timestamp_utc" in result.columns
        assert "node_id" in result.columns
        assert not result.is_empty()

    def test_missing_columns_handled(self):
        df = pd.DataFrame({
            "interval_start_utc": [pd.Timestamp("2024-01-01", tz="UTC")],
            "location": ["TH_NP15_GEN-APND"],
            "lmp": [55.0],
        })
        result = _normalize_lmp(df, market="RTM", source="gridstatus")
        # Should not raise; missing columns become None
        assert "lmp" in result.columns


class TestFuelMixNormalization:
    def test_fuelmix_normalization(self):
        df = pd.DataFrame({
            "interval_start_utc": [pd.Timestamp("2024-01-01", tz="UTC")],
            "solar": [5000.0],
            "wind": [2000.0],
            "batteries": [-100.0],     # GridStatus: lowercase
            "natural_gas": [10000.0],
            "large_hydro": [3000.0],
            "imports": [1500.0],
        })
        result = _normalize_fuelmix_gs(df)
        assert "solar_mw" in result.columns
        assert "wind_mw" in result.columns
        assert "renewable_total_mw" in result.columns
        assert result["renewable_total_mw"][0] == 7000.0
        # batteries=-100 → charging, so battery_charge_mw=100, discharge=0
        assert result["battery_charge_mw"][0] == 100.0
        assert result["battery_discharge_mw"][0] == 0.0
