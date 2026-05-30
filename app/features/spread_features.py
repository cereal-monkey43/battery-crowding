"""DA/RT spread features: decay, reversal, visibility."""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_zscore_np
from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w24h = p["24h"]
    w7d = p["7d"]
    w1h = p["1h"]
    w3h = p["3h"]

    rt = df["rt_lmp"].to_numpy().astype(float)
    da = df["da_lmp"].to_numpy().astype(float) if "da_lmp" in df.columns else np.zeros_like(rt)

    da_rt_spread = rt - da
    abs_spread = np.abs(da_rt_spread)

    spread_z_24h = rolling_zscore_np(abs_spread, w24h)
    spread_z_7d = rolling_zscore_np(abs_spread, w7d)
    spread_visibility = spread_z_24h.copy()

    # Forward-looking decay (computed in-sample for training labels)
    spread_decay_1h = np.full_like(abs_spread, np.nan)
    spread_decay_3h = np.full_like(abs_spread, np.nan)
    spread_reversal_1h = np.full(len(abs_spread), np.nan)
    spread_reversal_3h = np.full(len(abs_spread), np.nan)

    for i in range(len(abs_spread) - max(w1h, w3h)):
        spread_decay_1h[i] = abs_spread[i] - abs_spread[i + w1h]
        spread_decay_3h[i] = abs_spread[i] - abs_spread[i + w3h]
        spread_reversal_1h[i] = float(np.sign(da_rt_spread[i]) != np.sign(da_rt_spread[i + w1h]))
        spread_reversal_3h[i] = float(np.sign(da_rt_spread[i]) != np.sign(da_rt_spread[i + w3h]))

    df = df.with_columns([
        pl.Series("da_rt_spread", da_rt_spread),
        pl.Series("abs_spread", abs_spread),
        pl.Series("spread_z_24h", spread_z_24h),
        pl.Series("spread_z_7d", spread_z_7d),
        pl.Series("spread_visibility", spread_visibility),
        pl.Series("spread_decay_1h", spread_decay_1h),
        pl.Series("spread_decay_3h", spread_decay_3h),
        pl.Series("spread_reversal_1h", spread_reversal_1h),
        pl.Series("spread_reversal_3h", spread_reversal_3h),
    ])

    return df
