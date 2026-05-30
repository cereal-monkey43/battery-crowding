"""Net load ramp features."""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w1h = p["1h"]
    w3h = p["3h"]

    solar = df["solar_mw"].to_numpy().astype(float) if "solar_mw" in df.columns else np.zeros(len(df))
    wind = df["wind_mw"].to_numpy().astype(float) if "wind_mw" in df.columns else np.zeros(len(df))
    load = df["actual_load_mw"].to_numpy().astype(float) if "actual_load_mw" in df.columns else np.zeros(len(df))

    net_load = load - solar - wind
    net_load_ramp_1h = np.abs(net_load - np.roll(net_load, w1h))
    net_load_ramp_3h = np.abs(net_load - np.roll(net_load, w3h))
    net_load_ramp_1h[:w1h] = 0.0
    net_load_ramp_3h[:w3h] = 0.0

    df = df.with_columns([
        pl.Series("net_load_mw", net_load),
        pl.Series("net_load_ramp_1h", net_load_ramp_1h),
        pl.Series("net_load_ramp_3h", net_load_ramp_3h),
    ])

    return df
