"""Renewable oversupply and share-of-load features."""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_zscore_np
from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w7d = p["7d"]

    solar = df["solar_mw"].to_numpy().astype(float) if "solar_mw" in df.columns else np.zeros(len(df))
    wind = df["wind_mw"].to_numpy().astype(float) if "wind_mw" in df.columns else np.zeros(len(df))
    load = df["actual_load_mw"].to_numpy().astype(float) if "actual_load_mw" in df.columns else np.ones(len(df)) * 25000

    safe_load = np.where(load > 1, load, 1.0)
    renewable_share = (solar + wind) / safe_load

    z_share = rolling_zscore_np(renewable_share, w7d)
    neg_freq = df["negative_price_frequency_7d"].to_numpy().astype(float) if "negative_price_frequency_7d" in df.columns else np.zeros(len(df))
    z_neg_freq = rolling_zscore_np(neg_freq, w7d)

    if "total_curtailment_mw" in df.columns:
        curtailment = df["total_curtailment_mw"].to_numpy().astype(float)
        z_curtailment = rolling_zscore_np(curtailment, w7d)
        renewable_oversupply_score = z_share + z_neg_freq + z_curtailment
    else:
        renewable_oversupply_score = z_share + z_neg_freq

    df = df.with_columns([
        pl.Series("renewable_share_of_load", renewable_share),
        pl.Series("renewable_oversupply_score", renewable_oversupply_score),
    ])

    return df
