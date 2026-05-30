"""Base LMP features: price levels, spikes, negative prices."""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_quantile_np, rolling_zscore_np
from app.utils.time import freq_periods


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean that always returns len(arr) elements."""
    result = np.full(len(arr), np.nan)
    w = min(window, len(arr))
    for i in range(w - 1, len(arr)):
        result[i] = arr[i - w + 1 : i + 1].mean()
    return result


def compute(rt_lmp: pl.DataFrame, da_lmp: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    n_rows = len(rt_lmp)
    w30d = min(p["30d"], n_rows)
    w7d = min(p["7d"], n_rows)
    w24h = min(p["24h"], n_rows)

    df = rt_lmp.sort("timestamp_utc").select([
        pl.col("timestamp_utc"),
        pl.col("lmp").alias("rt_lmp"),
        pl.col("congestion").alias("congestion_component"),
        pl.col("energy").alias("energy_component"),
        pl.col("losses").alias("losses_component"),
    ])

    # Join DA LMP
    if not da_lmp.is_empty():
        da = da_lmp.sort("timestamp_utc").select([
            pl.col("timestamp_utc"),
            pl.col("lmp").alias("da_lmp"),
        ])
        # DA is hourly; join by nearest hour
        df = df.with_columns(
            pl.col("timestamp_utc").dt.truncate("1h").alias("_join_ts")
        )
        da = da.with_columns(
            pl.col("timestamp_utc").dt.truncate("1h").alias("_join_ts")
        ).select(["_join_ts", "da_lmp"])
        df = df.join(da, on="_join_ts", how="left").drop("_join_ts")
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("da_lmp"))

    rt = df["rt_lmp"].to_numpy().astype(float)

    # Rolling quantiles for spike/negative detection
    q95_30d = rolling_quantile_np(rt, w30d, 0.95)
    q20_7d = rolling_quantile_np(rt, w7d, 0.20)
    q80_7d = rolling_quantile_np(rt, w7d, 0.80)

    price_spike = (rt > q95_30d).astype(int)
    negative_price = (rt < 0).astype(int)

    spike_freq_7d = _rolling_mean(price_spike.astype(float), w7d)
    neg_freq_7d = _rolling_mean(negative_price.astype(float), w7d)

    vol_24h = rolling_quantile_np(np.abs(np.diff(rt, prepend=rt[0])), w24h, 0.75)

    df = df.with_columns([
        pl.Series("price_spike", price_spike.astype(float)),
        pl.Series("negative_price", negative_price.astype(float)),
        pl.Series("spike_frequency_7d", spike_freq_7d),
        pl.Series("negative_price_frequency_7d", neg_freq_7d),
        pl.Series("price_volatility_24h", vol_24h),
        pl.Series("rt_lmp_q20_7d", q20_7d),
        pl.Series("rt_lmp_q80_7d", q80_7d),
    ])

    df = df.with_columns([
        pl.col("timestamp_utc").dt.hour().alias("hour_of_day"),
        pl.col("timestamp_utc").dt.weekday().alias("day_of_week"),
        pl.col("timestamp_utc").dt.month().alias("month"),
    ])

    return df
