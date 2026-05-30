"""Congestion component features: intensity, persistence, tail ratio."""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_quantile_np, rolling_zscore_np
from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w24h = p["24h"]
    w7d = p["7d"]
    w30d = p["30d"]

    if "congestion_component" not in df.columns:
        df = df.with_columns(pl.lit(0.0).alias("congestion_component"))

    cong = df["congestion_component"].to_numpy().astype(float)
    abs_cong = np.abs(cong)

    congestion_intensity = abs_cong
    congestion_z_24h = rolling_zscore_np(cong, w24h)

    # Persistence: fraction of last 24h where |congestion| > 80th pct of 30d
    q80_30d = rolling_quantile_np(abs_cong, w30d, 0.80)
    above_thresh = (abs_cong > q80_30d).astype(float)
    congestion_persistence_24h = np.convolve(above_thresh, np.ones(w24h) / w24h, mode="same")

    # Tail ratio: 95th pct / median over 7d
    q95_7d = rolling_quantile_np(abs_cong, w7d, 0.95)
    q50_7d = rolling_quantile_np(abs_cong, w7d, 0.50)
    congestion_tail_ratio_7d = np.where(q50_7d > 1e-6, q95_7d / q50_7d, 1.0)

    df = df.with_columns([
        pl.Series("congestion_intensity", congestion_intensity),
        pl.Series("congestion_z_24h", congestion_z_24h),
        pl.Series("congestion_persistence_24h", congestion_persistence_24h),
        pl.Series("congestion_tail_ratio_7d", congestion_tail_ratio_7d),
    ])

    return df
